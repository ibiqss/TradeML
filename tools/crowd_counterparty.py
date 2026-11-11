"""F1's unknowns, measured (descriptive; plan analysis/reports/crowd_counterparty_20261111/PLAN_crowd_counterparty.md).
Usage: python tools/crowd_counterparty.py OUT_DIR [--draws 2000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import big_move_study as b  # noqa: E402

COINS = ("BTC", "ETH", "SOL")
TH = 0.75
FIT_WIN, FIT_MIN = 365, 180


# ------------------------------------------------------------------ pure parts
def day_bootstrap_diff(x, mask, days, draws, rng):
    """Mean of x where mask minus mean where not mask, resampling calendar days (rows of one day move together). Returns (diff, two-sided p)."""
    d = pd.DataFrame(dict(x=x, m=mask.astype(bool), day=days))
    g = d.groupby("day")
    s1, n1 = g.apply(lambda q: q.x[q.m].sum()).to_numpy(), g.apply(lambda q: q.m.sum()).to_numpy()
    s0, n0 = g.apply(lambda q: q.x[~q.m].sum()).to_numpy(), g.apply(lambda q: (~q.m).sum()).to_numpy()
    est = s1.sum() / n1.sum() - s0.sum() / n0.sum()
    idx = rng.integers(0, len(s1), (draws, len(s1)))
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = s1[idx].sum(1) / n1[idx].sum(1) - s0[idx].sum(1) / n0[idx].sum(1)
    bs = bs[np.isfinite(bs)]
    return float(est), float(min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0))))


def permutation_p(a, b_, draws, rng):
    """Two-sided p for the difference of means of two groups."""
    a, b_ = np.asarray(a, float), np.asarray(b_, float)
    a, b_ = a[np.isfinite(a)], b_[np.isfinite(b_)]
    if len(a) < 3 or len(b_) < 3:
        return float("nan")
    allv, n = np.r_[a, b_], len(a)
    obs = abs(a.mean() - b_.mean())
    sims = np.array([abs(np.mean(p[:n]) - np.mean(p[n:])) for p in (rng.permutation(allv) for _ in range(draws))])
    return float((np.sum(sims >= obs) + 1) / (draws + 1))


def episodes(side):
    """Episode id per row for consecutive equal non-zero sides; -1 when flat."""
    s = np.asarray(side, float)
    ep, cur, prev = np.full(len(s), -1), -1, 0.0
    for i, v in enumerate(s):
        if v != 0 and v != prev:
            cur += 1
        if v != 0:
            ep[i] = cur
        prev = v
    return ep


def rolling_fit_residual(y, X, horizon=3, win=FIT_WIN, minp=FIT_MIN):
    """Residual of y on X with OLS fitted on the previous `win` rows whose target was already known (row index <= i - horizon). NaN in the warm-up."""
    y, A = np.asarray(y, float), np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    fit, res = np.full(len(y), np.nan), np.full(len(y), np.nan)
    ok = np.isfinite(y) & np.isfinite(A).all(axis=1)
    for i in range(len(y)):
        lo, hi = max(0, i - horizon - win + 1), i - horizon + 1
        tr = np.flatnonzero(ok[lo:hi]) + lo if hi > lo else np.array([], int)
        if len(tr) >= minp and ok[i]:
            beta, *_ = np.linalg.lstsq(A[tr], y[tr], rcond=None)
            fit[i] = float(A[i] @ beta)
            res[i] = y[i] - fit[i]
    return fit, res


def period_labels(index, half, sel1):
    t = pd.DatetimeIndex(index)
    return np.where(t < half, "half1", np.where(t < sel1, "half2", "test"))


def group_means(r, pos, period):
    """Mean r in bps of aligned (pos) and against rows per period."""
    r, pos, period = np.asarray(r, float), np.asarray(pos, bool), np.asarray(period)
    out = {}
    for p in ("half1", "half2", "test"):
        m = period == p
        out[p] = dict(aligned_bps=round(float(r[m & pos].mean()) * 1e4, 1) if (m & pos).any() else None, against_bps=round(float(r[m & ~pos].mean()) * 1e4, 1) if (m & ~pos).any() else None, n=int(m.sum()))
    return out


def tercile_means(x, y):
    """Mean of y in three equal-count groups of x (rank order)."""
    d = pd.DataFrame(dict(x=x, y=y)).dropna()
    if len(d) < 9:
        return {}
    d["g"] = pd.qcut(d["x"].rank(method="first"), 3, labels=["low", "mid", "high"])
    return {str(k): dict(n=int(len(v)), mean_bps=round(float(v["y"].mean()) * 1e4, 1)) for k, v in d.groupby("g", observed=True)}


# ------------------------------------------------------------------ data
def load(L, ca, cc):
    import liquidations_edge as le
    grid, days = L.grid, L.days
    out = {}
    for s in COINS:
        f = L.fr[s]
        m = pd.read_parquet(ca.REFSNAP / f"futures_context/{s}USDT_metrics_5m.parquet", columns=["create_time", "sum_open_interest", "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio", "sum_taker_long_short_vol_ratio"])
        m.index = cc._utc(m["create_time"]) + pd.Timedelta(minutes=5)
        m = m.sort_index()
        k = lambda col: cc.known(m[col].astype(float).replace(0.0, np.nan).dropna(), grid)  # noqa: E731
        oi, tc, tm, tk = k("sum_open_interest"), k("count_toptrader_long_short_ratio"), k("sum_toptrader_long_short_ratio"), k("sum_taker_long_short_vol_ratio")
        h = pd.DataFrame(dict(close=f["close"], z24=f["z24"], top_money_z=cc.z(np.log(tm)).rolling(24, min_periods=12).mean(), top_count_z=cc.z(np.log(tc)).rolling(24, min_periods=12).mean(),
                              size_z=cc.z(np.log(tm) - np.log(tc)).rolling(24, min_periods=12).mean(), top_money_log=np.log(tm), oi=oi, log_taker=np.log(tk)), index=grid)
        liq = le.hourly_liq(s).reindex(grid)
        h["liq_long"], h["liq_short"] = liq["LL"], liq["LS"]
        out[s] = h
    return out


def rows_for(L, H, rc):
    days = L.days
    rows = []
    for s in COINS:
        h = H[s]
        w = L.w[s].fillna(0.0).where(L.fr[s]["z24"].reindex(days).abs() >= TH, 0.0)
        side = np.sign(w.reindex(days).fillna(0.0))
        at, nxt = h.reindex(days), h.reindex(days + pd.Timedelta(hours=24))
        nxt.index = days
        ep = episodes(side.to_numpy())
        r = side * (nxt["close"] / at["close"] - 1)
        hours = h["close"].pct_change(fill_method=None).abs()
        # same-day (intraday) aggregates over the 24 hours after the decision
        hourly = h.assign(ret_abs=hours)
        day_key = (hourly.index - pd.Timedelta(hours=1)).floor("D")
        g = hourly.groupby(day_key)
        liq_l, liq_s = g["liq_long"].sum(min_count=1), g["liq_short"].sum(min_count=1)
        taker = g["log_taker"].mean()
        peak_hour = g["ret_abs"].apply(lambda x: int(x.idxmax().hour) if x.notna().any() else -1)
        d = pd.DataFrame(dict(coin=s, side=side, ep=ep, r=r, crowd_z=at["z24"], top_money_z=at["top_money_z"], top_count_z=at["top_count_z"], size_z=at["size_z"], top_money_log=at["top_money_log"],
                              oi_change=nxt["oi"] / at["oi"] - 1, crowd_unwind=-side * (nxt["z24"] - at["z24"]), top_money_shift=side * (nxt["top_money_z"] - at["top_money_z"]),
                              taker_press=side * taker.reindex(days), peak_hour=peak_hour.reindex(days),
                              crowd_liq=np.where(side < 0, liq_l.reindex(days), liq_s.reindex(days)), past_r24=np.log(at["close"] / h["close"].reindex(days - pd.Timedelta(hours=24)).to_numpy()),
                              past_r72=np.log(at["close"] / h["close"].reindex(days - pd.Timedelta(hours=72)).to_numpy()), past_r168=np.log(at["close"] / h["close"].reindex(days - pd.Timedelta(hours=168)).to_numpy()),
                              dz72=at["z24"] - h["z24"].reindex(days - pd.Timedelta(hours=72)).to_numpy()), index=days)
        cl = pd.Series(d["crowd_liq"].astype(float), index=days)
        lz = np.log1p(cl)
        d["crowd_liq_z"] = (lz - lz.shift(1).rolling(60, min_periods=30).mean()) / lz.shift(1).rolling(60, min_periods=30).std()
        fit, res = rolling_fit_residual(d["dz72"], d[["past_r24", "past_r72", "past_r168"]])
        d["dz_fit"], d["dz_resid"] = fit, res
        rows.append(d)
    A = pd.concat(rows)
    A = A[(A.index >= rc.SEL0) & (A.index < rc.END)]
    for k in ("top_money_z", "top_count_z", "size_z"):
        A[f"al_{k}"] = A["side"] * A[k]
    A["al_top_money_raw"] = A["side"] * np.sign(A["top_money_log"])
    return A


# ------------------------------------------------------------------ study
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    import combo_context_study as cc
    import crowd_context_all as ca
    import research_core as rc
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "crowd_counterparty.json"
    if path.exists():
        raise SystemExit(f"{path} exists; reports are not overwritten")
    rc.use_costs("REAL_USDT_BNB")
    L = rc.lab()
    rng = np.random.default_rng(20261111)
    A = rows_for(L, load(L, ca, cc), rc)
    act = A[A["side"] != 0].copy()
    act["day"] = act.index
    act.to_parquet(out / "coin_days.parquet")
    res = dict(schema_version="crowd_counterparty_v1", label="descriptive; no rule is derived", active_coin_days=int(len(act)), mean_r_bps=round(float(act["r"].mean()) * 1e4, 1), s1={}, s2={}, s3={})
    act["period"] = period_labels(act.index, rc.HALF, rc.SEL1)

    # S1
    pv = {}
    for k in ("al_top_money_z", "al_top_count_z", "al_size_z", "al_top_money_raw"):
        x = act.dropna(subset=[k, "r"])
        pos = (x[k] > 0).to_numpy()
        diff, p = day_bootstrap_diff(x["r"].to_numpy(), pos, x["day"].to_numpy(), a.draws, rng)
        rho = spearmanr(x[k], x["r"]).correlation
        pv[k] = p
        res["s1"][k] = dict(n=int(len(x)), share_aligned=round(float(pos.mean()), 3), aligned_bps=round(float(x["r"][pos].mean()) * 1e4, 1), against_bps=round(float(x["r"][~pos].mean()) * 1e4, 1), diff_bps=round(diff * 1e4, 1), p=round(p, 4), spearman=round(float(rho), 3),
                            by_period=group_means(x["r"].to_numpy(), pos, x["period"].to_numpy()))
    q = b.bh(pv)
    for k in pv:
        res["s1"][k]["q"] = round(q[k], 4)

    # S2 + S4: win / loss / middle coin-days
    hi, lo = act["r"].quantile(0.9), act["r"].quantile(0.1)
    grp = np.where(act["r"] >= hi, "win", np.where(act["r"] <= lo, "loss", "middle"))
    feats = ("crowd_liq_z", "oi_change", "crowd_unwind", "top_money_shift", "taker_press", "al_top_money_z", "al_top_count_z", "al_size_z", "crowd_z", "dz_resid")
    pv2 = {}
    for k in feats:
        v = act[k].astype(float)
        if k == "crowd_z":
            v = v.abs()
        w_, l_, m_ = v[grp == "win"], v[grp == "loss"], v[grp == "middle"]
        p = permutation_p(w_.dropna(), l_.dropna(), a.draws, rng)
        pv2[k] = p
        res["s2"][k] = dict(win=round(float(w_.mean()), 4), loss=round(float(l_.mean()), 4), middle=round(float(m_.mean()), 4), n_win=int(w_.notna().sum()), n_loss=int(l_.notna().sum()), p_win_vs_loss=round(p, 4), spearman_with_r=round(float(spearmanr(v, act["r"], nan_policy="omit").correlation), 3))
    q2 = b.bh({k: v for k, v in pv2.items() if np.isfinite(v)})
    for k in q2:
        res["s2"][k]["q"] = round(q2[k], 4)
    res["s2"]["peak_hour_share"] = {g: (act.loc[grp == g, "peak_hour"].value_counts(normalize=True).sort_index().round(3).to_dict()) for g in ("win", "loss", "middle")}
    res["s2"]["liquidation_coverage"] = dict(first=str(act["crowd_liq_z"].first_valid_index()), rows=int(act["crowd_liq_z"].notna().sum()))
    res["s2"]["thresholds_bps"] = dict(win=round(float(hi) * 1e4, 1), loss=round(float(lo) * 1e4, 1))

    # S3: episode start
    act["crowd_side"] = -act["side"]
    first = act.groupby(["coin", "ep"]).head(1).copy()
    pnl = act.groupby(["coin", "ep"])["r"].sum()
    first["episode_r"] = pnl.reindex(list(zip(first["coin"], first["ep"]))).to_numpy()
    first["own_push"] = first["crowd_side"] * first["dz_resid"]
    first["resid_share"] = first["dz_resid"].abs() / (first["dz_resid"].abs() + first["dz_fit"].abs())
    for k in ("own_push", "resid_share"):
        x = first.dropna(subset=[k, "episode_r"])
        res["s3"][k] = dict(episodes=int(len(x)), spearman=round(float(spearmanr(x[k], x["episode_r"]).correlation), 3), terciles=tercile_means(x[k], x["episode_r"]))
    res["s3"]["fit_r2_mean"] = round(float(1 - np.nanvar(act["dz_resid"]) / np.nanvar(act["dz72"])), 3)
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)), flush=True)


if __name__ == "__main__":
    main()
