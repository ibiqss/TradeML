"""The crowd defined by its losses on Hyperliquid (plan analysis/reports/hl_cohorts_20261113/PLAN_hl_cohorts.md). Descriptive: no rule, no ledger row.
Usage: python tools/hl_cohorts.py OUT_DIR [--draws 2000] [--snap data/snapshots/hydromancer_20261113]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import hl_positions as hp  # noqa: E402

COINS = ("BTC", "ETH", "SOL")
SMALL_MAX, WINDOW_D, MIN_TRANS, NEAR = 1e5, 60, 20, 0.05
FORM_EVERY, FWD_D, MIN_FWD = 30, 30, 10
LAST_DAY = pd.Timestamp("2026-10-14", tz="UTC")
DAY = pd.Timedelta(days=1)


# ------------------------------------------------------------------ pure parts
def pain(size, notional, entry, small):
    """Small accounts, each side: share of notional under water and notional-weighted unrealised return. u = side * (mark / entry - 1)."""
    size, usd, entry = np.asarray(size, float), np.abs(np.asarray(notional, float)), np.asarray(entry, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.sign(size) * (usd / np.abs(size) / entry - 1)
    out = {}
    for name, m in (("long", size > 0), ("short", size < 0)):
        m = m & np.asarray(small, bool) & np.isfinite(u)
        tot = usd[m].sum()
        out[f"UW_{name}"] = float(usd[m & (u < 0)].sum() / tot) if tot > 0 else float("nan")
        out[f"U_{name}"] = float((usd[m] * u[m]).sum() / tot) if tot > 0 else float("nan")
    return out


def liq_map(size, notional, liq, near=NEAR):
    """DOWN = long notional whose liquidation price is 0..near below the mark, UP = short notional 0..near above, both over total long notional."""
    size, usd, liq = np.asarray(size, float), np.abs(np.asarray(notional, float)), np.asarray(liq, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mark = usd / np.abs(size)
        d = np.where(size > 0, (mark - liq) / mark, (liq - mark) / mark)
    ok = np.isfinite(d) & (d >= 0) & (d <= near)
    tot = usd[size > 0].sum()
    return (float(usd[ok & (size > 0)].sum() / tot), float(usd[ok & (size < 0)].sum() / tot)) if tot > 0 else (float("nan"), float("nan"))


def cohorts(ret, count, present, min_trans=MIN_TRANS):
    """Losers = bottom third, winners = top third of trailing return among wallets with at least min_trans transitions and a position today.
    ret, count: Series by wallet; present: index of wallets holding a position today. Returns (losers index, winners index)."""
    r = ret[(count.reindex(ret.index).fillna(0) >= min_trans) & ret.index.isin(present) & np.isfinite(ret)]
    if len(r) < 30:
        return r.index[:0], r.index[:0]
    lo, hi = r.quantile(1 / 3), r.quantile(2 / 3)
    return r.index[r <= lo], r.index[r >= hi]


def partial_rho(x, y, controls):
    """Spearman correlation of x and y after removing the controls: OLS on ranks, correlation of the residuals."""
    Z = np.column_stack([np.asarray(c, float) for c in controls]) if len(controls) else np.empty((len(x), 0))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(Z).all(axis=1)
    if ok.sum() < 10:
        return float("nan")
    rx, ry = rankdata(x[ok]), rankdata(y[ok])
    R = np.column_stack([np.ones(ok.sum())] + [rankdata(Z[ok, j]) for j in range(Z.shape[1])])
    ex, ey = rx - R @ np.linalg.lstsq(R, rx, rcond=None)[0], ry - R @ np.linalg.lstsq(R, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1]) if ex.std() > 0 and ey.std() > 0 else float("nan")


def split_periods(day, period, min_pre=30):
    """Sub-period labels for the verdict: pre / post gap; when the pre-gap part has fewer than min_pre rows, the post-gap part is split in two
    halves at its median day instead (labels h1 / h2) and the pre-gap rows get no label."""
    period = np.asarray(period, dtype=object)
    if (period == "pre").sum() >= min_pre:
        return period
    d = pd.DatetimeIndex(day)
    post = period == "post"
    cut = d[post].sort_values()[post.sum() // 2] if post.any() else None
    return np.where(post & (d < cut), "h1", np.where(post, "h2", None)) if cut is not None else np.full(len(period), None, dtype=object)


def verdict(value, ci, by_period, sign):
    """Plan rule: expected sign, 90 % interval excludes zero, both sub-periods agree."""
    ok = lambda v: v is not None and np.isfinite(v) and np.sign(v) == sign  # noqa: E731
    if not ok(value):
        return "DESTEKLENMIYOR"
    excl = ci[0] is not None and ci[1] is not None and (ci[0] > 0 if sign > 0 else ci[1] < 0)
    return "DESTEKLENIYOR" if excl and all(ok(v) for v in by_period.values()) else "BELIRSIZ"


# ------------------------------------------------------------------ study
def build(snap):
    """Per coin-day features and the per-wallet daily profit table (transitions between consecutive labelled snapshots)."""
    rows, trans, prev = [], {}, None
    holders = {}
    for p in sorted((snap / "perp").glob("date=*.parquet")):
        d = pd.read_parquet(p, columns=["user", "market", "size", "notional", "entry_price", "liquidation_price", "account_value", "snapshot_ms"])
        day = hp.label_day(d["snapshot_ms"].iloc[0]) if len(d) else None
        if day is None or day > LAST_DAY + DAY:
            prev = None if day is None else prev
            continue
        d = d[d["size"] != 0]
        d["mark"] = d["notional"].abs() / d["size"].abs()
        px = d.groupby("market")["mark"].median()
        if prev is not None and prev[0] == day - DAY:
            q = prev[1]
            dpx = (px - prev[2]).reindex(q["market"]).to_numpy()
            g = pd.DataFrame(dict(user=q["user"].to_numpy(), pnl=q["size"].to_numpy() * dpx, gross=q["notional"].abs().to_numpy()))
            g = g[np.isfinite(g["pnl"])].groupby("user").sum()
            trans[day] = g  # profit realised between day - 1 and day, known at day
        holders[day] = d[["user", "market", "size", "notional"]]
        for coin in COINS:
            c = d[d["market"] == coin]
            if c.empty:
                continue
            dn, up = liq_map(c["size"], c["notional"], c["liquidation_price"])
            rows.append(dict(day=day, coin=coin, hl_px=float(px[coin]), DOWN5=dn, UP5=up, **pain(c["size"], c["notional"], c["entry_price"], c["account_value"] < SMALL_MAX)))
        prev = (day, d[["user", "market", "size", "notional"]], px)
    return pd.DataFrame(rows), trans, holders


def trailing(trans, day, window=WINDOW_D):
    """(return on notional, number of transitions) per wallet over the transitions that ended in (day - window, day]."""
    use = [g for t, g in trans.items() if day - pd.Timedelta(days=window) < t <= day]
    if not use:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    a = pd.concat(use)
    s, n = a.groupby(level=0).sum(), a.groupby(level=0).size()
    return (s["pnl"] / s["gross"]).replace([np.inf, -np.inf], np.nan), n


def forward(trans, day, window=FWD_D):
    use = [g for t, g in trans.items() if day < t <= day + pd.Timedelta(days=window)]
    if not use:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    a = pd.concat(use)
    s, n = a.groupby(level=0).sum(), a.groupby(level=0).size()
    return (s["pnl"] / s["gross"]).replace([np.inf, -np.inf], np.nan), n


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--snap", default=str(ROOT / "data/snapshots/hydromancer_20261113"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "hl_cohorts.json"
    if path.exists():
        raise SystemExit(f"{path} exists; reports are not overwritten")
    import research_core as rc
    T, trans, holders = build(Path(a.snap))
    print(len(T), "coin-days,", len(trans), "transitions", flush=True)
    rng = np.random.default_rng(20261113)
    r4 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 4)  # noqa: E731

    # cohorts per day
    co, formation = [], []
    days = sorted(holders)
    last_form = None
    for day in days:
        ret, cnt = trailing(trans, day)
        h = holders[day]
        los, win = cohorts(ret, cnt, pd.Index(h["user"].unique()))
        if len(los) == 0:
            continue
        h3 = h[h["market"].isin(COINS)]
        sign_usd = np.sign(h3["size"]) * h3["notional"].abs()
        for coin in COINS:
            m = (h3["market"] == coin).to_numpy()
            tot_long = h3["notional"].abs()[m & (h3["size"] > 0).to_numpy()].sum()
            co.append(dict(day=day, coin=coin, NETL=float(sign_usd[m & h3["user"].isin(los).to_numpy()].sum() / tot_long), NETW=float(sign_usd[m & h3["user"].isin(win).to_numpy()].sum() / tot_long),
                           n_losers=int(len(los)), n_winners=int(len(win))))
        if last_form is None or day - last_form >= pd.Timedelta(days=FORM_EVERY):
            f_ret, f_cnt = forward(trans, day)
            both = pd.concat([ret.rename("past"), f_ret.rename("next"), f_cnt.rename("n")], axis=1).dropna()
            both = both[(both["n"] >= MIN_FWD) & both.index.isin(ret.index[cnt.reindex(ret.index).fillna(0) >= MIN_TRANS])]
            if len(both) >= 200:
                formation.append(dict(day=str(day)[:10], wallets=int(len(both)), rho=r4(hp.rho(both["past"].to_numpy(), both["next"].to_numpy())),
                                      losers_next=r4(both.loc[both.index.isin(los), "next"].mean()), winners_next=r4(both.loc[both.index.isin(win), "next"].mean()),
                                      losers_next_median=r4(both.loc[both.index.isin(los), "next"].median()), winners_next_median=r4(both.loc[both.index.isin(win), "next"].median())))
                last_form = day
    T = T.merge(pd.DataFrame(co), on=["day", "coin"], how="left").sort_values(["coin", "day"]).reset_index(drop=True)

    # outcomes and controls
    L = rc.lab()
    ext = []
    for s in COINS:
        c = L.fr[s]["close"]
        cd = c.reindex(L.days)
        w = rc.crowd_targets(s).reindex(L.days)
        ext.append(pd.DataFrame(dict(day=L.days, coin=s, side=np.sign(w.to_numpy()), bn_fwd=(c.shift(-24) / c - 1).reindex(L.days).to_numpy(), r72=np.log(c / c.shift(72)).reindex(L.days).to_numpy(),
                                     r24=np.log(c / c.shift(24)).reindex(L.days).to_numpy(), r30=np.log(cd / cd.shift(30)).to_numpy(), sig=cd.pct_change(fill_method=None).rolling(30, min_periods=20).std().to_numpy())))
    T = T.merge(pd.concat(ext), on=["day", "coin"], how="left")
    nxt = T[["day", "coin", "hl_px"]].rename(columns=dict(hl_px="hl_px_next"))
    nxt["day"] = nxt["day"] - DAY
    T = T.merge(nxt, on=["day", "coin"], how="left")
    T["fwd"] = np.log(T["hl_px_next"] / T["hl_px"])
    T = T[T["day"] <= LAST_DAY].copy()
    T["period"] = [hp.period_of(d) for d in T["day"]]
    T["week"] = (T["day"].dt.tz_convert(None) - pd.Timestamp("2020-01-06")).dt.days // 7
    T["FUEL"], T["IMB"] = T["DOWN5"] + T["UP5"], T["DOWN5"] - T["UP5"]
    T["absfwd"], T["shock"] = T["fwd"].abs() / T["sig"], T["r24"].abs() / T["sig"]
    A = T[T["side"].notna() & (T["side"] != 0)].copy()
    A["R"] = A["side"] * A["bn_fwd"]
    A["UW"] = np.where(A["side"] < 0, A["UW_long"], A["UW_short"])   # we are short -> the crowd is long
    A["U"] = np.where(A["side"] < 0, A["U_long"], A["U_short"])
    A["CL"], A["CW"], A["mom"] = -A["side"] * A["NETL"], -A["side"] * A["NETW"], A["side"] * A["r72"]
    prev = A[["day", "coin", "side", "UW", "U", "CL"]].rename(columns=lambda c: c if c in ("day", "coin") else f"prev_{c}")
    prev["day"] = prev["day"] + DAY
    A = A.merge(prev, on=["day", "coin"], how="left")
    for k in ("UW", "U", "CL"):
        A[f"prev_{k}"] = A[f"prev_{k}"].where(A["prev_side"] == A["side"])
    T.to_csv(out / "coin_days.csv", index=False)
    A.to_csv(out / "f1_days.csv", index=False)

    def test(frame, x, y, controls=(), sign=1, terc=None):
        f = frame.dropna(subset=[x, y, *controls])
        st = (lambda q: partial_rho(q[x], q[y], [q[c] for c in controls])) if controls else (lambda q: hp.rho(q[x], q[y]))
        arr = {k: f[k].to_numpy(float) for k in (x, y, *controls)}
        val = st(arr)
        ci = [r4(v) for v in hp.block_boot(st, arr, f["week"].to_numpy(), a.draws, rng)] if len(f) >= 30 else [None, None]
        sp = split_periods(f["day"], f["period"])
        bp = {p: r4(st({k: f.loc[sp == p, k].to_numpy(float) for k in (x, y, *controls)})) for p in [q for q in ("pre", "post", "h1", "h2") if (sp == q).any()]}
        o = dict(n=int(len(f)), rho=r4(val), ci=ci, by_period=bp, by_coin={s: r4(st({k: f.loc[f["coin"] == s, k].to_numpy(float) for k in (x, y, *controls)})) for s in COINS}, verdict=verdict(val, ci, bp, sign))
        if terc:
            t = pd.qcut(f[x], 3, labels=["low", "mid", "high"], duplicates="drop")
            o["tercile_mean_bps"] = {str(k): r4(v * 1e4) for k, v in f.groupby(t, observed=True)[terc].mean().items()}
        return o

    def mean_test(frame, k, sign):
        f = frame.dropna(subset=[k])
        st = lambda q: float(np.mean(q[k]))  # noqa: E731
        val = st({k: f[k].to_numpy(float)})
        ci = [r4(v) for v in hp.block_boot(st, {k: f[k].to_numpy(float)}, f["week"].to_numpy(), a.draws, rng)]
        sp = split_periods(f["day"], f["period"])
        bp = {p: r4(f.loc[sp == p, k].mean()) for p in [q for q in ("pre", "post", "h1", "h2") if (sp == q).any()]}
        return dict(n=int(len(f)), mean=r4(val), ci=ci, by_period=bp, by_coin={s: r4(f.loc[f["coin"] == s, k].mean()) for s in COINS}, verdict=verdict(val, ci, bp, sign))

    res = dict(schema_version="hl_cohorts_v1", coin_days=int(len(T)), f1_coin_days=int(len(A)), cohort_days=int(T["NETL"].notna().sum() // len(COINS)), transitions=int(len(trans)),
               wallets_per_cohort_median=dict(losers=r4(T["n_losers"].median()), winners=r4(T["n_winners"].median())),
               levels=dict(UW_long=r4(T["UW_long"].mean()), UW_short=r4(T["UW_short"].mean()), U_long=r4(T["U_long"].mean()), U_short=r4(T["U_short"].mean()), DOWN5=r4(T["DOWN5"].mean()), UP5=r4(T["UP5"].mean()),
                           NETL=r4(T["NETL"].mean()), NETW=r4(T["NETW"].mean())))
    res["A1"] = test(A, "prev_UW", "R", sign=1, terc="R")
    res["A2"] = test(A, "prev_UW", "R", controls=("mom",), sign=1)
    res["B1_losers"] = mean_test(A, "CL", 1)
    res["B1_winners"] = mean_test(A, "CW", -1)
    res["B2"] = test(T, "NETL", "fwd", sign=-1, terc="fwd")
    res["B3"] = test(T, "NETL", "fwd", controls=("r72", "r30"), sign=-1)
    rhos = [f["rho"] for f in formation if f["rho"] is not None]
    res["B4"] = dict(formation_dates=formation, mean_rho=r4(np.mean(rhos)) if rhos else None, positive=int(sum(r > 0 for r in rhos)), dates=len(rhos),
                     losers_next_mean=r4(np.mean([f["losers_next"] for f in formation])) if formation else None, winners_next_mean=r4(np.mean([f["winners_next"] for f in formation])) if formation else None)
    res["C1"] = test(T, "FUEL", "absfwd", controls=("shock",), sign=1)
    res["C2"] = test(T, "IMB", "fwd", controls=("r72",), sign=-1, terc="fwd")
    res["info"] = dict(A_same_day=test(A, "UW", "R", sign=1, terc="R"), A_U_prev=test(A, "prev_U", "R", sign=-1, terc="R"), B_winners_fwd=test(T, "NETW", "fwd", sign=1, terc="fwd"),
                       B_winners_fwd_partial=test(T, "NETW", "fwd", controls=("r72", "r30"), sign=1), B_prev_losers_load_R=test(A, "prev_CL", "R", sign=1, terc="R"),
                       C1_raw=test(T, "FUEL", "absfwd", sign=1), C2_raw=test(T, "IMB", "fwd", sign=-1),
                       corr_NETL_r30=r4(hp.rho(T["NETL"].to_numpy(float), T["r30"].to_numpy(float))), corr_UW_mom=r4(hp.rho(A["UW"].to_numpy(float), A["mom"].to_numpy(float))))
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
