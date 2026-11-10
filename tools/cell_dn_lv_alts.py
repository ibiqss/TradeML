"""CELL_DN_LV unchanged on coins it was never run on (plan analysis/reports/cell_dn_lv_alts_20261110/PLAN_cell_dn_lv_alts.md).
Usage: python tools/cell_dn_lv_alts.py OUT_DIR [--reps 2000]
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
import regime_cell_rules as rcr  # noqa: E402
import regime_manager as rm  # noqa: E402

ALTS = ("AVAX", "LTC", "DOT", "NEAR", "BCH", "TRX", "ATOM", "ETC", "XRP", "BNB", "DOGE", "ADA", "LINK")
CORE = ("BTC", "ETH", "SOL")
HOLD, SIDE_COST, STRESS_COST = 3, 0.0005, 0.0010
MIN_TRADES, P_MAX = 30, 0.10


# ------------------------------------------------------------------ pure parts
def coin_frame(f, days, cell):
    """Daily frame with exactly the columns cell_dn_lv reads, built from one coin's hourly context frame."""
    c = f["close"].reindex(days)
    sig = c.pct_change(fill_method=None).rolling(30, min_periods=20).std()
    oi = f["oi_72h_z"].reindex(days).replace([np.inf, -np.inf], np.nan)
    return pd.DataFrame(dict(c=c, sig=sig, size=(0.20 / (sig * math.sqrt(365))).clip(upper=2.0), P_oi=b.trailing_pct(oi).to_numpy(), funding=f["funding_z"].reindex(days), cell=cell.reindex(days).fillna("NA")), index=days)


def trades(d, signal, start, end, hold=HOLD, side_cost=SIDE_COST):
    """Non-overlapping entries of one coin with gross and net (round trip at side_cost) returns."""
    sig = signal(d).reindex(d.index).fillna(0.0)
    c = d["c"].to_numpy()
    out = []
    for i in b.one_at_a_time(sig.to_numpy(), hold):
        t = d.index[i]
        if start <= t < end and i + hold < len(c) and np.isfinite(c[i]) and np.isfinite(c[i + hold]):
            side = float(sig.iloc[i])
            g = side * (c[i + hold] / c[i] - 1)
            out.append(dict(t=t, i=i, side=side, gross=g, net=g - 2 * side_cost))
    return out


def clustered_t(values, times, days=7):
    """t of the mean with errors clustered in fixed calendar blocks of `days` (trades of different coins on the same days are not independent)."""
    v = pd.Series(np.asarray(values, float), index=pd.DatetimeIndex(times))
    if len(v) < 3:
        return float("nan"), 0
    key = (v.index.tz_convert(None) - pd.Timestamp("2020-01-01")).days // days
    e = (v - v.mean()).groupby(key).sum()
    se = math.sqrt(float((e ** 2).sum())) / len(v)
    return (float(v.mean() / se) if se > 0 else float("nan")), int(len(e))


def random_control(rows, pools, closes, reps, rng, hold=HOLD, side_cost=SIDE_COST):
    """Mean net of same coin / month / side random entries, `reps` draws. rows carry coin, t, side; pools[coin][month] -> candidate indices."""
    sims = np.zeros((reps, len(rows)))
    for j, q in enumerate(rows):
        pool = pools[q["coin"]][q["t"].tz_convert(None).to_period("M")]
        ix = pool[rng.integers(len(pool), size=reps)]
        c = closes[q["coin"]]
        sims[:, j] = q["side"] * (c[ix + hold] / c[ix] - 1) - 2 * side_cost
    return sims.mean(axis=1)


def decide(n, mean_net, p_cluster, p_random, period_means, mean_stress):
    gates = dict(min_trades=n >= MIN_TRADES, positive_and_significant=mean_net > 0 and p_cluster <= P_MAX, random_control=p_random <= P_MAX,
                 periods_nonnegative=all(v >= 0 for v in period_means.values() if v is not None) and all(v is not None for v in period_means.values()), cost_stress=mean_stress > 0)
    return ("DOGRULANDI" if all(gates.values()) else "DOGRULANMADI"), gates


# ------------------------------------------------------------------ study
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args()
    from scipy.stats import norm
    import crowd_economics as ce
    import crowd_serious20 as s20
    import crowd_stack_robust as sr
    import research_core as rc
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "cell_dn_lv_alts.json"
    if path.exists():
        raise SystemExit(f"{path} exists; reports are not overwritten")
    rc.use_costs("REAL_USDT_BNB")
    L = rc.lab()
    days = L.days
    btc = L.fr["BTC"]
    cell = rm.regime_labels(btc["tsmom"].reindex(days), b.trailing_pct(btc["rv7_rv90"].reindex(days)))
    rng = np.random.default_rng(20261110)
    res = dict(schema_version="cell_dn_lv_alts_v1", rule="regime_cell_rules.cell_dn_lv", side_cost=SIDE_COST, groups={})

    def group(coins, label):
        frames = {s: coin_frame(L.fr[s], days, cell) for s in coins}
        rows = []
        for s, d in frames.items():
            rows += [dict(coin=s, **q) for q in trades(d, rcr.cell_dn_lv, rc.SEL0, rc.END)]
        if not rows:
            return dict(trades=0)
        T = pd.DataFrame(rows)
        t_stat, clusters = clustered_t(T["net"], T["t"])
        pools, closes = {}, {}
        for s, d in frames.items():
            c = d["c"].to_numpy()
            ok = (d.index >= rc.SEL0) & (d.index < rc.END) & np.isfinite(c) & np.r_[np.isfinite(c[HOLD:]), np.zeros(HOLD, bool)]
            ix = pd.Series(np.flatnonzero(ok), index=d.index[ok])
            pools[s] = {p: g.to_numpy() for p, g in ix.groupby(ix.index.tz_convert(None).to_period("M"))}
            closes[s] = c
        sims = random_control(rows, pools, closes, a.reps, rng)
        per = {k: (round(float(T.loc[m, "net"].mean()) * 1e4, 1) if m.any() else None) for k, m in dict(half1=T["t"] < rc.HALF, half2=(T["t"] >= rc.HALF) & (T["t"] < rc.SEL1), test=T["t"] >= rc.SEL1).items()}
        stress = float((T["gross"] - 2 * STRESS_COST).mean())
        srt = np.sort(T["net"].to_numpy())[::-1]
        W = {}
        for s, d in frames.items():
            W[s] = b.weights(rcr.cell_dn_lv(d).reindex(d.index).fillna(0.0), d["size"], HOLD)[0]
        old_t, ce.TAKER = ce.TAKER, SIDE_COST
        try:
            parts = []
            for s in coins:
                n_, _, _ = ce.coin_book(L.fr[s], W[s], pd.Series(1 / len(coins), index=days), "taker", None)
                x = s20.win(n_, sr.START, sr.END)
                parts.append(x[(x.index >= rc.SEL0) & (x.index < rc.END)])
        finally:
            ce.TAKER = old_t
        net = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        sl = rc.sleeves()
        status, gates = decide(len(T), float(T["net"].mean()), float(1 - norm.cdf(t_stat)) if np.isfinite(t_stat) else 1.0, float(np.mean(sims >= T["net"].mean())), {k: (v / 1e4 if v is not None else None) for k, v in per.items()}, stress)
        g = dict(status=status, gates=gates, trades=len(T), entry_weeks=clusters, coins_with_trades=int(T["coin"].nunique()), by_coin=T.groupby("coin").size().to_dict(), by_year=T.groupby(T["t"].dt.year).size().to_dict(),
                 mean_net_bps=round(float(T["net"].mean()) * 1e4, 1), median_net_bps=round(float(T["net"].median()) * 1e4, 1), win=round(float((T["net"] > 0).mean()), 3), t_weekly=round(t_stat, 2), p_weekly_one_sided=round(float(1 - norm.cdf(t_stat)), 4) if np.isfinite(t_stat) else None,
                 random_mean_net_bps=round(float(sims.mean()) * 1e4, 1), random_p=round(float(np.mean(sims >= T["net"].mean())), 4), period_mean_net_bps=per, period_trades={k: int(m.sum()) for k, m in dict(half1=T["t"] < rc.HALF, half2=(T["t"] >= rc.HALF) & (T["t"] < rc.SEL1), test=T["t"] >= rc.SEL1).items()},
                 stress_mean_net_bps=round(stress * 1e4, 1), drop_best={str(k): round(float(srt[k:].mean()) * 1e4, 1) for k in (5, 10) if k < len(srt)}, by_year_mean_net_bps={int(y): round(float(v) * 1e4, 1) for y, v in T.groupby(T["t"].dt.year)["net"].mean().items()},
                 daily=dict(perf=rc.perf(net), periods={k: v["sharpe"] for k, v in rc.periods(net).items()}, corr_f1=round(float(net.reindex(sl.index).fillna(0).corr(sl["CROWD_F1"])), 2), corr_trend=round(float(net.reindex(sl.index).fillna(0).corr(sl["TREND_LONG"])), 2), contribution=rc.contribution(net.reindex(sl.index).fillna(0.0), sl)))
        net.rename(label).to_frame().to_parquet(out / f"{label}_daily_net.parquet")
        T.to_csv(out / f"{label}_trades.csv", index=False)
        return g

    res["groups"]["ALTS"] = group(ALTS, "ALTS")
    res["groups"]["CORE_REFERENCE"] = group(CORE, "CORE")
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)), flush=True)


if __name__ == "__main__":
    main()
