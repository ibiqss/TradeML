"""H2 market-wide crowding (plan analysis/reports/f1_marketwide_20261119/PLAN_f1_marketwide.md).

MW(D, side) = near-liquidation (within 10 %) small-account (< 100 k USD) notional on `side` across every Hyperliquid perp market / all small-account
notional, from the snapshot labelled D - 1; MWP = its percentile among its own past values (>= 30). F1 coin-days (BTC / ETH / SOL, to 2026-10-14)
are paired with MWP on the crowd's side and compared top third vs bottom third.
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
import hl_positions as hp  # noqa: E402
import research_core as rc  # noqa: E402

PLAN = "analysis/reports/f1_marketwide_20261119/PLAN_f1_marketwide.md"
SNAP = ROOT / "data/snapshots/hydromancer_all_20261119"
COINS = ("BTC", "ETH", "SOL")
LAST = pd.Timestamp("2026-10-14", tz="UTC")
MIN_HIST, SEED, DRAWS, TOP = 30, 20261120, 2000, 50


def day_stats(d):
    """One snapshot -> per-market small-account rows: near10 long / short, small notional long / short, total OI."""
    d = d[np.isfinite(d["size"].astype(float)) & (d["size"].astype(float) != 0)]
    size, notional = d["size"].astype(float).to_numpy(), d["notional"].astype(float).abs().to_numpy()
    mk = d["market"].to_numpy()
    px = pd.Series(notional).groupby(mk).sum() / pd.Series(np.abs(size)).groupby(mk).sum()
    p = px.reindex(mk).to_numpy()
    liq = d["liquidation_price"].astype(float).to_numpy()
    small = hp.bucket(d["account_value"].astype(float).to_numpy()) <= 2
    long = size > 0
    near = np.isfinite(liq) & (liq > 0) & (np.abs(liq / p - 1) <= 0.10)
    f = pd.DataFrame(dict(market=mk, n=notional, sl=notional * (small & long), ss=notional * (small & ~long),
                          nl=notional * (small & long & near), ns=notional * (small & ~long & near)))
    g = f.groupby("market").sum()
    g["oi"] = g.pop("n") / 2  # each contract appears once long and once short
    return g


def build(snap=SNAP):
    rows = []
    for p in sorted((snap / "perp").glob("date=*.parquet")):
        d = pd.read_parquet(p, columns=["market", "size", "notional", "liquidation_price", "account_value", "snapshot_ms"])
        day = hp.label_day(d["snapshot_ms"].iloc[0]) if len(d) else None
        if day is None:
            continue
        g = day_stats(d)
        g["day"] = day
        rows.append(g.reset_index())
    return pd.concat(rows, ignore_index=True)


def mw(per_market, exclude=()):
    """Per day: MW_long, MW_short (near-liquidation small notional by side / all small notional) and top-50 breadth."""
    out = []
    for day, g in per_market.groupby("day"):
        g = g[~g["market"].isin(exclude)]
        tot = g["sl"].sum() + g["ss"].sum()
        top = g.nlargest(TOP, "oi")
        out.append(dict(day=day, mw_long=g["nl"].sum() / tot, mw_short=g["ns"].sum() / tot,
                        br_long=float((top["sl"] > top["ss"]).mean()), br_short=float((top["ss"] > top["sl"]).mean())))
    return pd.DataFrame(out).sort_values("day").reset_index(drop=True)


def past_pct(values, min_hist=MIN_HIST):
    """Percentile of values[i] among values[:i] (strictly past); nan until min_hist past values."""
    v = np.asarray(values, float)
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        h = v[:i][np.isfinite(v[:i])]
        if np.isfinite(v[i]) and len(h) >= min_hist:
            out[i] = (np.sum(h < v[i]) + 0.5 * np.sum(h == v[i])) / len(h)
    return out


def pair(M, tag):
    """F1 coin-days with MWP of the crowd's side, from the snapshot labelled D - 1."""
    L = rc.lab()
    M = M.copy()
    for s in ("long", "short"):
        M[f"p_{s}"] = past_pct(M[f"mw_{s}"])
        M[f"bp_{s}"] = past_pct(M[f"br_{s}"])
    M["day"] = M["day"] + pd.Timedelta(days=1)  # snapshot D - 1 is used at the decision of D
    M = M.set_index("day")
    rows = []
    for coin in COINS:
        w = rc.crowd_targets(coin, 0.75).reindex(L.days).fillna(0.0)
        c = L.fr[coin]["close"].reindex(L.days)
        R = (c.shift(-1) / c - 1)
        for day in L.days[(L.days <= LAST)]:
            s = np.sign(w[day])
            if s == 0 or day not in M.index or not np.isfinite(R[day]):
                continue
            side = "long" if s < 0 else "short"
            rows.append(dict(day=day, coin=coin, side=int(s), mwp=M.at[day, f"p_{side}"], bwp=M.at[day, f"bp_{side}"], R=float(s * R[day]), tag=tag))
    X = pd.DataFrame(rows)
    X["week"] = (X["day"].dt.tz_convert(None) - pd.Timestamp("2020-01-06")).dt.days // 7
    return X


def boot_terciles(X, col, draws=DRAWS, seed=SEED):
    rng = np.random.default_rng(seed)
    V = X[X[col].notna()]
    hi, lo = V[col] >= 2 / 3, V[col] <= 1 / 3
    d0 = V.loc[hi, "R"].mean() - V.loc[lo, "R"].mean()
    groups = [g for _, g in V.groupby("week")]
    out = []
    for _ in range(draws):
        S = pd.concat([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        h, l_ = S[col] >= 2 / 3, S[col] <= 1 / 3
        if h.any() and l_.any():
            out.append(S.loc[h, "R"].mean() - S.loc[l_, "R"].mean())
    out = np.array(out)
    return dict(n_high=int(hi.sum()), n_low=int(lo.sum()), mean_high_bps=round(float(V.loc[hi, "R"].mean() * 1e4), 1),
                mean_low_bps=round(float(V.loc[lo, "R"].mean() * 1e4), 1), diff_bps=round(float(d0 * 1e4), 1),
                p_diff_le_0=round(float((out <= 0).mean()), 4), ci90_bps=[round(float(np.quantile(out, q) * 1e4), 1) for q in (0.05, 0.95)])


def run(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    rc.use_costs()
    cache = out_dir / "per_market.parquet"
    P = pd.read_parquet(cache) if cache.exists() else build()
    if not cache.exists():
        P.to_parquet(cache)
    X = pair(mw(P), "all")
    V = X[X["mwp"].notna()]
    mid = V["day"].sort_values().iloc[len(V) // 2]
    t1 = boot_terciles(V, "mwp")
    halves = {h: boot_terciles(G, "mwp", draws=200)["diff_bps"] for h, G in (("h1", V[V["day"] < mid]), ("h2", V[V["day"] >= mid]))}
    verdict = "SUPPORTED" if t1["diff_bps"] > 0 and t1["p_diff_le_0"] <= 0.10 and all(v > 0 for v in halves.values()) else (
        "NOT_SUPPORTED" if t1["diff_bps"] <= 0 else "INCONCLUSIVE")
    rng = np.random.default_rng(SEED)
    groups = [g for _, g in V.groupby("week")]
    rhos = [pd.concat([groups[j] for j in rng.integers(0, len(groups), len(groups))])[["mwp", "R"]].corr("spearman").iloc[0, 1] for _ in range(500)]
    res = dict(schema_version="f1_marketwide_v1", plan=PLAN, snapshot_days=int(P["day"].nunique()), markets_median=int(P.groupby("day")["market"].nunique().median()),
               f1_coin_days=int(len(X)), with_mwp=int(len(V)), split=str(mid)[:10],
               T1=dict(**t1, halves_bps=halves, verdict=verdict),
               T2=dict(spearman=round(float(V[["mwp", "R"]].corr("spearman").iloc[0, 1]), 4), ci90=[round(float(np.nanquantile(rhos, q)), 4) for q in (0.05, 0.95)]))
    Xo = pair(mw(P, exclude=COINS), "other")
    res["T3_other_markets"] = boot_terciles(Xo[Xo["mwp"].notna()], "mwp")
    res["secondary"] = dict(by_side={str(s): boot_terciles(G, "mwp", draws=500) for s, G in V.groupby("side")},
                            breadth=boot_terciles(X[X["bwp"].notna()], "bwp"),
                            abs_R_spearman=round(float(V.assign(a=V["R"].abs())[["mwp", "a"]].corr("spearman").iloc[0, 1]), 4))
    X.to_csv(out_dir / "coin_days.csv", index=False)
    (out_dir / "f1_marketwide.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "analysis/reports/f1_marketwide_20261119/raw"))
    a = ap.parse_args()
    out = Path(a.out)
    if (out / "f1_marketwide.json").exists():
        raise SystemExit("report exists; not overwritten")
    print(json.dumps(run(out), indent=1, default=str))


if __name__ == "__main__":
    main()
