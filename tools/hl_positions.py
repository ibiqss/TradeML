"""Who is on which side on Hyperliquid (plan analysis/reports/hl_positions_20261113/PLAN_hl_positions.md). Descriptive: no rule, no ledger row.
Usage: python tools/hl_positions.py OUT_DIR [--draws 2000] [--snap data/snapshots/hydromancer_20261113]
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

COINS = ("BTC", "ETH", "SOL")
EDGES = (1e3, 1e4, 1e5, 1e6)
BUCKETS = ("B1", "B2", "B3", "B4", "B5")
SMALL = ("B1", "B2", "B3")
GAP0, GAP1 = pd.Timestamp("2025-10-24", tz="UTC"), pd.Timestamp("2025-12-16", tz="UTC")
MAX_LATE_H = 6


# ------------------------------------------------------------------ pure parts
def bucket(account_value):
    """0..4 for account value below 1k, 10k, 100k, 1M, and at or above 1M."""
    return np.searchsorted(np.asarray(EDGES), np.asarray(account_value, float), side="right")


def label_day(snapshot_ms, max_late_h=MAX_LATE_H):
    """UTC day D when the snapshot was taken in [D 00:00, D 00:00 + max_late_h); None otherwise."""
    t = pd.Timestamp(int(snapshot_ms), unit="ms", tz="UTC")
    return t.floor("D") if t - t.floor("D") < pd.Timedelta(hours=max_late_h) else None


def bucket_stats(size, notional, liq, account_value, close):
    """Per size bucket: accounts, USD and coin on each side, and the USD whose liquidation price is within 10 % / 5 % of `close`.
    A long is near when (close - liq) / close <= x, a short when (liq - close) / close <= x; positions without a liquidation price are never near."""
    size, usd, liq = np.asarray(size, float), np.abs(np.asarray(notional, float)), np.asarray(liq, float)
    b, long = bucket(account_value), size > 0
    dist = np.where(long, (close - liq) / close, (liq - close) / close)
    rows = []
    for k, name in enumerate(BUCKETS):
        for side, m in (("long", (b == k) & long), ("short", (b == k) & (size < 0))):
            rows.append(dict(bucket=name, side=side, n=int(m.sum()), usd=float(usd[m].sum()), coin=float(np.abs(size[m]).sum()),
                             near10=float(usd[m & (dist <= 0.10)].sum()), near5=float(usd[m & (dist <= 0.05)].sum())))
    return rows


def top_share(notional, n=20):
    """Share of gross notional held by the n largest positions."""
    u = np.sort(np.abs(np.asarray(notional, float)))[::-1]
    return float(u[:n].sum() / u.sum()) if u.sum() > 0 else float("nan")


def wide(daily):
    """One row per day and coin from the long bucket table: HL_ACC, NET_b, ACC_b, crowd-free building blocks."""
    p = daily.pivot_table(index=["day", "coin"], columns=["bucket", "side"], values=["n", "usd", "coin_size", "near10", "near5", "liq_usd"], aggfunc="sum").fillna(0.0)
    out = pd.DataFrame(index=p.index)
    tot_long = sum(p[("usd", b, "long")] for b in BUCKETS)
    out["HL_ACC"] = np.log(sum(p[("n", b, "long")] for b in BUCKETS) / sum(p[("n", b, "short")] for b in BUCKETS))
    for b in BUCKETS:
        out[f"NET_{b}"] = (p[("usd", b, "long")] - p[("usd", b, "short")]) / tot_long
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"ACC_{b}"] = np.log(p[("n", b, "long")] / p[("n", b, "short")])
        for s in ("long", "short"):
            for v in ("usd", "coin_size", "near10", "near5", "liq_usd"):
                out[f"{v}_{b}_{s}"] = p[(v, b, s)]
    return out.replace([np.inf, -np.inf], np.nan).reset_index()


def block_boot(stat, arrays, blocks, draws, rng):
    """90 % interval of stat(arrays) resampling whole blocks; arrays: dict of equal-length numpy arrays."""
    blocks = np.asarray(blocks)
    idx = [np.flatnonzero(blocks == k) for k in pd.unique(blocks)]
    vals = []
    for _ in range(draws):
        take = np.concatenate([idx[j] for j in rng.integers(len(idx), size=len(idx))])
        v = stat({k: a[take] for k, a in arrays.items()})
        if np.isfinite(v):
            vals.append(v)
    return [float(np.quantile(vals, 0.05)), float(np.quantile(vals, 0.95))] if vals else [float("nan")] * 2


def rho(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok]).statistic) if ok.sum() >= 10 and np.ptp(a[ok]) > 0 and np.ptp(b[ok]) > 0 else float("nan")


def period_of(day):
    return "pre" if day < GAP0 else ("post" if day >= GAP1 else "gap")


# ------------------------------------------------------------------ study
def build_daily(snap, closes):
    """Long table: day, coin, bucket, side -> n, usd, coin_size, near10, near5, liq_usd (liquidated during the following 24 h, by the bucket at the snapshot)."""
    rows, tops, skipped = [], [], []
    for p in sorted((snap / "perp").glob("date=*.parquet")):
        d = pd.read_parquet(p)
        day = label_day(d["snapshot_ms"].iloc[0]) if len(d) else None
        if day is None:
            skipped.append(p.name)
            continue
        lp = snap / "liquidations" / f"date={day:%Y-%m-%d}.parquet"
        liq = pd.read_parquet(lp, columns=["coin", "direction", "size", "price", "timestamp", "address"]) if lp.exists() else None
        for coin in COINS:
            g = d[d["market"] == coin]
            close = closes[coin].get(day, np.nan)
            if g.empty or not np.isfinite(close):
                continue
            st = bucket_stats(g["size"], g["notional"], g["liquidation_price"], g["account_value"], close)
            lq = {}
            if liq is not None:
                f = liq[(liq["coin"] == coin) & (liq["timestamp"] >= day) & (liq["timestamp"] < day + pd.Timedelta(days=1))]
                usd = f["size"].astype(float) * f["price"].astype(float)
                bk = f["address"].map(dict(zip(g["user"], bucket(g["account_value"])))).fillna(-1).astype(int)
                side = np.where(f["direction"] == "Close Long", "long", np.where(f["direction"] == "Close Short", "short", "other"))
                lq = usd.groupby([bk.to_numpy(), side]).sum().to_dict()
            for r in st:
                rows.append(dict(day=day, coin=coin, snapshot_ms=int(d["snapshot_ms"].iloc[0]), coin_size=r.pop("coin"), liq_usd=float(lq.get((BUCKETS.index(r["bucket"]), r["side"]), 0.0)), **r))
            for s in ("long", "short"):
                rows.append(dict(day=day, coin=coin, snapshot_ms=int(d["snapshot_ms"].iloc[0]), bucket="UNMATCHED", side=s, n=0, usd=0.0, coin_size=0.0, near10=0.0, near5=0.0, liq_usd=float(lq.get((-1, s), 0.0))))
            tops.append(dict(day=day, coin=coin, top20_share=top_share(g["notional"]), accounts=int(len(g))))
    return pd.DataFrame(rows), pd.DataFrame(tops), skipped


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--snap", default=str(ROOT / "data/snapshots/hydromancer_20261113"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "hl_positions.json"
    if path.exists():
        raise SystemExit(f"{path} exists; reports are not overwritten")
    import f1_win_anatomy as fa
    import research_core as rc
    L = rc.lab()
    grid, rng = L.grid, np.random.default_rng(20261113)
    closes = {s: L.fr[s]["close"].reindex(L.days) for s in COINS}
    daily, tops, skipped = build_daily(Path(a.snap), closes)
    daily.to_csv(out / "daily.csv", index=False)
    W = wide(daily[daily["bucket"] != "UNMATCHED"]).merge(tops, on=["day", "coin"])
    un = daily[daily["bucket"] == "UNMATCHED"].pivot_table(index=["day", "coin"], columns="side", values="liq_usd", aggfunc="sum").add_prefix("liq_usd_UNMATCHED_").reset_index()
    W = W.merge(un, on=["day", "coin"], how="left")
    # F1 side, Binance ratio and forward return at the same decision time
    ext = []
    for s in COINS:
        ratio = pd.Series(fa.raw_series(s, grid)["ratio"], index=grid).reindex(L.days)
        w = rc.crowd_targets(s).reindex(L.days)
        c = L.fr[s]["close"]
        ext.append(pd.DataFrame(dict(day=L.days, coin=s, bn_ratio=np.log(ratio.to_numpy()), side=np.sign(w.to_numpy()), fwd=(c.shift(-24) / c - 1).reindex(L.days).to_numpy())))
    W = W.merge(pd.concat(ext), on=["day", "coin"], how="left").sort_values(["coin", "day"]).reset_index(drop=True)
    W["period"] = [period_of(d) for d in W["day"]]
    W["week"] = (W["day"].dt.tz_convert(None) - pd.Timestamp("2020-01-06")).dt.days // 7
    r4 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 4)  # noqa: E731
    res = dict(schema_version="hl_positions_v1", snapshot_days=int(W["day"].nunique()), first_day=str(W["day"].min())[:10], last_day=str(W["day"].max())[:10], skipped_files=skipped,
               snapshot_delay_minutes=dict(median=r4((pd.to_datetime(daily["snapshot_ms"], unit="ms", utc=True) - daily["day"]).dt.total_seconds().median() / 60),
                                           max=r4((pd.to_datetime(daily["snapshot_ms"], unit="ms", utc=True) - daily["day"]).dt.total_seconds().max() / 60)),
               accounts_median={s: int(W.loc[W["coin"] == s, "accounts"].median()) for s in COINS}, top20_share_median={s: r4(W.loc[W["coin"] == s, "top20_share"].median()) for s in COINS})

    def ci(frame, cols, stat):
        f = frame.dropna(subset=cols)
        return [r4(x) for x in block_boot(stat, {k: f[k].to_numpy(float) for k in cols}, f["week"].to_numpy(), a.draws, rng)] if len(f) >= 20 else [None, None]

    # S1 same crowd?
    V = W[W["bn_ratio"].notna()].copy()
    V["d_hl"] = V.groupby("coin")["HL_ACC"].diff().where(V.groupby("coin")["day"].diff() == pd.Timedelta(days=1))
    V["d_bn"] = V.groupby("coin")["bn_ratio"].diff().where(V.groupby("coin")["day"].diff() == pd.Timedelta(days=1))
    res["S1"] = {}
    for s in COINS:
        g = V[V["coin"] == s]
        st_l, st_d = (lambda q: rho(q["HL_ACC"], q["bn_ratio"])), (lambda q: rho(q["d_hl"], q["d_bn"]))
        res["S1"][s] = dict(days=int(len(g)), level_rho=r4(rho(g["HL_ACC"].to_numpy(), g["bn_ratio"].to_numpy())), level_ci=ci(g, ["HL_ACC", "bn_ratio"], st_l),
                            change_rho=r4(rho(g["d_hl"].to_numpy(), g["d_bn"].to_numpy())), change_ci=ci(g, ["d_hl", "d_bn"], st_d),
                            level_by_period={p: r4(rho(g.loc[g["period"] == p, "HL_ACC"].to_numpy(), g.loc[g["period"] == p, "bn_ratio"].to_numpy())) for p in ("pre", "post")},
                            hl_acc_mean=r4(g["HL_ACC"].mean()), bn_ratio_mean=r4(g["bn_ratio"].mean()))

    # S2 who is the counterparty?
    A = V[V["side"].notna() & (V["side"] != 0)].copy()
    for b in BUCKETS:
        A[f"CN_{b}"] = -A["side"] * A[f"NET_{b}"]
        A[f"CA_{b}"] = -A["side"] * A[f"ACC_{b}"]
    A["CN_small"] = A[[f"CN_{b}" for b in SMALL]].sum(axis=1)
    A["R"] = A["side"] * A["fwd"]
    A["b5_with_us"] = (A["CN_B5"] < 0).astype(float)
    res["S2"] = dict(all_days={b: dict(net=r4(V[f"NET_{b}"].mean()), acc=r4(V[f"ACC_{b}"].mean())) for b in BUCKETS}, f1_coin_days=int(len(A)), f1_by_period={p: int((A["period"] == p).sum()) for p in ("pre", "post")}, buckets={})
    mean_of = lambda k: (lambda q: float(np.mean(q[k])))  # noqa: E731
    for b in list(BUCKETS) + ["small"]:
        k = f"CN_{b}"
        res["S2"]["buckets"][b] = dict(crowd_net=r4(A[k].mean()), ci=ci(A, [k], mean_of(k)), by_period={p: r4(A.loc[A["period"] == p, k].mean()) for p in ("pre", "post")}, by_coin={s: r4(A.loc[A["coin"] == s, k].mean()) for s in COINS},
                                       crowd_acc=r4(A[f"CA_{b}"].mean()) if b != "small" else None)
    res["S2"]["b5_with_us_share"] = dict(share=r4(A["b5_with_us"].mean()), ci=ci(A, ["b5_with_us"], mean_of("b5_with_us")), by_period={p: r4(A.loc[A["period"] == p, "b5_with_us"].mean()) for p in ("pre", "post")},
                                         by_coin={s: r4(A.loc[A["coin"] == s, "b5_with_us"].mean()) for s in COINS})

    # S3 relation with the F1 result
    def crowd_side(frame, v, buckets):
        lo, sh = sum(frame[f"{v}_{b}_long"] for b in buckets), sum(frame[f"{v}_{b}_short"] for b in buckets)
        return np.where(frame["side"] < 0, lo, sh)  # we are short -> the crowd is long

    A["near10_small"] = crowd_side(A, "near10", SMALL) / crowd_side(A, "usd", SMALL)
    A["near5_small"] = crowd_side(A, "near5", SMALL) / crowd_side(A, "usd", SMALL)
    A["b5_ours"] = -A["CN_B5"]
    prev = A[["day", "coin", "b5_ours", "CN_small", "near10_small", "near5_small", "side"]].rename(columns=lambda c: c if c in ("day", "coin") else f"prev_{c}")
    prev["day"] = prev["day"] + pd.Timedelta(days=1)
    A = A.merge(prev, on=["day", "coin"], how="left")
    for k in ("b5_ours", "CN_small", "near10_small", "near5_small"):  # the previous day's snapshot only counts when F1 held the same side then
        A[f"prev_{k}"] = A[f"prev_{k}"].where(A["prev_side"] == A["side"])
    res["S3"] = {}
    for k in ("b5_ours", "CN_small", "near10_small", "near5_small", "prev_b5_ours", "prev_CN_small", "prev_near10_small", "prev_near5_small"):
        f = A.dropna(subset=[k, "R"])
        t = pd.qcut(f[k], 3, labels=["low", "mid", "high"], duplicates="drop") if f[k].nunique() >= 3 else None
        res["S3"][k] = dict(n=int(len(f)), rho=r4(rho(f[k].to_numpy(), f["R"].to_numpy())), ci=ci(f, [k, "R"], lambda q, k=k: rho(q[k], q["R"])),
                            by_period={p: r4(rho(f.loc[f["period"] == p, k].to_numpy(), f.loc[f["period"] == p, "R"].to_numpy())) for p in ("pre", "post")},
                            tercile_mean_R_bps={str(n): r4(v * 1e4) for n, v in f.groupby(t, observed=True)["R"].mean().items()} if t is not None else None, value_mean=r4(f[k].mean()))

    # S4 who leaves on the big days?
    nxt = W[["day", "coin"] + [f"NET_{b}" for b in BUCKETS] + [f"coin_size_{b}_{s}" for b in BUCKETS for s in ("long", "short")]].rename(columns=lambda c: c if c in ("day", "coin") else f"next_{c}")
    nxt["day"] = nxt["day"] - pd.Timedelta(days=1)
    G = A.merge(nxt, on=["day", "coin"], how="inner").dropna(subset=["R"])
    lo_q, hi_q = G["R"].quantile(0.10), G["R"].quantile(0.90)
    res["S4"] = dict(coin_days=int(len(G)), cut_R=[r4(lo_q), r4(hi_q)], groups={})
    for name, m in (("best10", G["R"] >= hi_q), ("worst10", G["R"] <= lo_q), ("all", G["R"].notna())):
        g = G[m]
        row = dict(n=int(len(g)), R_mean=r4(g["R"].mean()), buckets={})
        crowd_long = g["side"] < 0
        liq_tot = 0.0
        for b in BUCKETS:
            size0 = np.where(crowd_long, g[f"coin_size_{b}_long"], g[f"coin_size_{b}_short"])
            size1 = np.where(crowd_long, g[f"next_coin_size_{b}_long"], g[f"next_coin_size_{b}_short"])
            usd0 = np.where(crowd_long, g[f"usd_{b}_long"], g[f"usd_{b}_short"])
            lq = np.where(crowd_long, g[f"liq_usd_{b}_long"], g[f"liq_usd_{b}_short"])
            liq_tot += float(lq.sum())
            row["buckets"][b] = dict(d_crowd_net=r4((-g["side"] * (g[f"next_NET_{b}"] - g[f"NET_{b}"])).mean()), crowd_size_change=r4(float(np.nanmean(np.log(size1 / size0)))),
                                     crowd_usd_share=r4(float(usd0.sum())), liq_usd=float(lq.sum()), liq_rate=r4(float(lq.sum() / usd0.sum())) if usd0.sum() > 0 else None)
        un_l = float(np.nansum(np.where(crowd_long, g["liq_usd_UNMATCHED_long"], g["liq_usd_UNMATCHED_short"])))
        tot_usd = sum(v["crowd_usd_share"] for v in row["buckets"].values())
        for b in BUCKETS:
            v = row["buckets"][b]
            v["crowd_usd_share"] = r4(v["crowd_usd_share"] / tot_usd) if tot_usd else None
            v["liq_share"] = r4(v.pop("liq_usd") / (liq_tot + un_l)) if liq_tot + un_l > 0 else None
        row["liq_unmatched_share"] = r4(float(un_l / (liq_tot + un_l))) if liq_tot + un_l > 0 else None
        row["liq_usd_total_musd"] = r4((liq_tot + float(un_l)) / 1e6)
        res["S4"]["groups"][name] = row
    A.to_csv(out / "f1_days.csv", index=False)
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")
    print("done", res["snapshot_days"], "snapshot days,", len(A), "F1 coin-days", flush=True)


if __name__ == "__main__":
    main()
