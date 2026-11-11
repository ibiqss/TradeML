"""Conditional long straddle on Deribit BTC / ETH (plan analysis/reports/long_straddle_20261111/PLAN_long_straddle.md).
Usage: python tools/long_straddle.py OUT_DIR [--reps 300]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import market_regime as mr  # noqa: E402

DERIBIT = ROOT / "data/snapshots/deribit_options_full_20261016"
COINS = ("BTC", "ETH")
FEE, FEE_CAP, SETTLE_FEE = 0.0003, 0.125, 0.00015
SPREAD, STRESS_SPREAD = 0.03, 0.06
WINDOW_H, MIN_DTE, MAX_DTE, TARGET_DTE, BAND, MIN_NEAR = 4, 2.0, 9.0, 3.0, 0.05, 3
HIGH, LOW = 0.80, 0.20
MIN_TRADES, P_MAX, Q_MAX, RANDOM_P_MAX = 30, 0.10, 0.20, 0.10
FAMILY = "long_straddle_v1"
PLAN = "analysis/reports/long_straddle_20261111/PLAN_long_straddle.md"
RULES = ("LS_IMPULSE", "LS_FUNDING", "LS_VOLUME", "LS_TWO", "LS_CHEAP")


# ------------------------------------------------------------------ pure parts
def quote(trades, t):
    """Expiry, ATM IV and index for the decision at t from the trades of the window before t. None when no expiry qualifies.
    Also returns the median premium of buyer-initiated near-the-money trades over mark (information only)."""
    w = trades[(trades["timestamp"] >= t - pd.Timedelta(hours=WINDOW_H)) & (trades["timestamp"] < t)].dropna(subset=["iv", "index_price"])
    if w.empty:
        return None
    w = w.sort_values("timestamp")
    names = w["instrument_name"].unique()
    exp, strike = {n: mr.expiry_of(n) for n in names}, {n: mr.strike_of(n) for n in names}
    e = w["instrument_name"].map(exp)
    dte = (e - t).dt.total_seconds() / 86400
    near = w[(dte >= MIN_DTE) & (dte <= MAX_DTE) & ((w["instrument_name"].map(strike) / w["index_price"] - 1).abs() <= BAND)].assign(expiry=e, dte=dte)
    n = near.groupby("expiry").size()
    ok = sorted(n[n >= MIN_NEAR].index, key=lambda x: (abs((x - t).total_seconds() / 86400 - TARGET_DTE), x))
    if not ok:
        return None
    g = near[near["expiry"] == ok[0]]
    buys = near[(near["direction"] == "buy") & (near["mark_price"] > 0)] if "direction" in near else near.iloc[:0]
    return dict(expiry=ok[0], iv=float(g["iv"].median()), s0=float(w["index_price"].iloc[-1]), n_near=int(len(g)),
                buy_over_mark=float((buys["price"] / buys["mark_price"] - 1).median()) if len(buys) else np.nan)


def settle_price(trades, expiry):
    """Mean index of the trades in the 30 minutes before expiry; NaN when there are none."""
    s = trades[(trades["timestamp"] >= expiry - pd.Timedelta(minutes=30)) & (trades["timestamp"] < expiry)]["index_price"]
    return float(s.mean()) if len(s) else float("nan")


def straddle_price(s0, iv_pct, t_years):
    """Black-Scholes value of a call + put struck at s0 (r = 0)."""
    return 2 * s0 * (2 * norm.cdf(iv_pct / 100 * math.sqrt(t_years) / 2) - 1)


def result(s0, st, iv_pct, t_years, spread=SPREAD):
    """Buy one call and one put struck at s0, hold to expiry. Everything divided by s0."""
    prem = straddle_price(s0, iv_pct, t_years)
    pay = abs(st - s0)
    leg = prem / 2
    cost = 2 * (min(FEE * s0, FEE_CAP * leg) + spread * leg) + (min(SETTLE_FEE * st, FEE_CAP * pay) if pay > 0 else 0.0)
    return dict(premium=prem / s0, payoff=pay / s0, cost=cost / s0, net=(pay - prem - cost) / s0, roi=(pay - prem - cost) / (prem + cost))


def entries(signal, expiry):
    """Positions of the entries when a position blocks new ones until its expiry. signal: bool array; expiry: array of Timestamps (NaT = no quote);
    index: decision times."""
    out, free = [], None
    for i, (t, s, e) in enumerate(zip(signal.index, signal.to_numpy(), expiry)):
        if s and pd.notna(e) and (free is None or t >= free):
            out.append(i)
            free = e
    return out


def week_key(times):
    return ((pd.DatetimeIndex(times).tz_convert(None) - pd.Timestamp("2020-01-06")).days // 7).to_numpy()


def clustered_t(values, keys):
    v = np.asarray(values, float)
    if len(v) < 3:
        return float("nan")
    e = pd.Series(v - v.mean()).groupby(np.asarray(keys)).sum()
    se = math.sqrt(float((e ** 2).sum())) / len(v)
    return float(v.mean() / se) if se > 0 else float("nan")


def decide(n, mean_net, p, q, period_means, mean_stress, coin_means, random_p):
    gates = dict(min_trades=n >= MIN_TRADES, positive_and_significant=mean_net > 0 and p <= P_MAX and q <= Q_MAX,
                 periods_nonnegative=all(v is not None and v >= 0 for v in period_means.values()), spread_stress=mean_stress > 0,
                 coins_nonnegative=all(v is not None and v >= 0 for v in coin_means.values()), random_control=random_p <= RANDOM_P_MAX)
    return ("PAPER-IZLEME" if all(gates.values()) else "RED"), gates


def signals(d):
    """Rule -> bool Series from a feature frame with P_impulse, P_funding, P_volume, P_ivrv."""
    hi = {k: (d[f"P_{k}"] >= HIGH).fillna(False) for k in ("impulse", "funding", "volume")}
    return dict(LS_IMPULSE=hi["impulse"], LS_FUNDING=hi["funding"], LS_VOLUME=hi["volume"], LS_TWO=(hi["impulse"].astype(int) + hi["funding"].astype(int) + hi["volume"].astype(int)) >= 2,
                LS_CHEAP=(d["P_ivrv"] <= LOW).fillna(False))


# ------------------------------------------------------------------ study
def build_quotes(coin):
    """One pass over the day files: quote for the decision at the end of each day, settlement index at 08:00 of each day."""
    q, settle = {}, {}
    cols = ["timestamp", "instrument_name", "direction", "price", "mark_price", "iv", "index_price"]
    for p in sorted((DERIBIT / coin).glob("*.parquet")):
        d = pd.read_parquet(p, columns=cols)
        day = pd.Timestamp(p.stem, tz="UTC")
        settle[day + pd.Timedelta(hours=8)] = settle_price(d, day + pd.Timedelta(hours=8))
        r = quote(d, day + pd.Timedelta(days=1))
        if r is not None:
            q[day + pd.Timedelta(days=1)] = r
    Q = pd.DataFrame.from_dict(q, orient="index")
    Q["st"] = Q["expiry"].map(settle)
    return Q


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{FAMILY}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; reports are not overwritten")
    import big_move_study as b
    import crowd_context_all as ca
    import research_core as rc
    import research_eval as ev
    rc.use_costs("REAL_USDT_BNB")
    L = rc.lab()
    P = b.panel(L, ca)
    D, skipped = {}, {}
    for coin in COINS:
        Q = build_quotes(coin)
        d = P[coin].join(Q, how="left")
        d["P_ivrv"] = b.trailing_pct(d["iv"] / (d["sig"] * math.sqrt(365) * 100)).to_numpy()  # before the cut: the warm-up uses the earlier days
        d = d[(d.index >= rc.SEL0) & (d.index < rc.END)].copy()
        d["T"] = (d["expiry"] - d.index.to_series()).dt.total_seconds() / (365 * 86400)
        valid = d["iv"].notna() & d["st"].notna() & d["s0"].notna()
        d.loc[~valid, "expiry"] = pd.NaT
        for name, sp in (("", SPREAD), ("stress_", STRESS_SPREAD)):
            R = pd.DataFrame([result(r.s0, r.st, r.iv, r.T, sp) if v else {} for r, v in zip(d.itertuples(), valid)], index=d.index)
            for k in R.columns:
                d[name + k] = R[k]
        D[coin], skipped[coin] = d, int((~valid).sum())
        print(coin, len(d), "days,", skipped[coin], "without a quote or settlement", flush=True)

    res = dict(schema_version=FAMILY, days={c: int(len(D[c])) for c in COINS}, skipped_days=skipped, assumptions=dict(spread=SPREAD, stress_spread=STRESS_SPREAD, fee=FEE, settle_fee=SETTLE_FEE, window_hours=WINDOW_H, dte=[MIN_DTE, MAX_DTE, TARGET_DTE]))
    allv = pd.concat([D[c].assign(coin=c) for c in COINS])
    allv = allv[allv["net"].notna()]
    res["unconditional"] = dict(days=int(len(allv)), mean_net_pct=round(float(allv["net"].mean()) * 100, 3), median_net_pct=round(float(allv["net"].median()) * 100, 3), win=round(float((allv["net"] > 0).mean()), 3),
                                mean_premium_pct=round(float(allv["premium"].mean()) * 100, 3), mean_payoff_pct=round(float(allv["payoff"].mean()) * 100, 3), mean_cost_pct=round(float(allv["cost"].mean()) * 100, 3),
                                mean_dte=round(float(allv["T"].mean() * 365), 2), mean_iv=round(float(allv["iv"].mean()), 1))
    res["buy_over_mark_median_pct"] = {c: {int(y): round(float(g) * 100, 2) for y, g in D[c]["buy_over_mark"].groupby(D[c].index.year).median().items()} for c in COINS}
    res["screen"] = {}
    for c in COINS:
        D[c] = D[c].assign(**{f"sig_{k}": v for k, v in signals(D[c]).items()})
    allv = pd.concat([D[c].assign(coin=c) for c in COINS])
    allv = allv[allv["net"].notna()]
    for k in RULES:
        on, off = allv[allv[f"sig_{k}"]], allv[~allv[f"sig_{k}"]]
        res["screen"][k] = dict(days_on=int(len(on)), mean_net_on_pct=round(float(on["net"].mean()) * 100, 3), mean_net_off_pct=round(float(off["net"].mean()) * 100, 3),
                                payoff_on_pct=round(float(on["payoff"].mean()) * 100, 3), premium_on_pct=round(float(on["premium"].mean()) * 100, 3),
                                payoff_off_pct=round(float(off["payoff"].mean()) * 100, 3), premium_off_pct=round(float(off["premium"].mean()) * 100, 3))

    sl = rc.sleeves()
    wk = lambda x: x.groupby(pd.DatetimeIndex(x.index).tz_convert(None).to_period("W-FRI")).sum()  # noqa: E731
    f1w, trw = wk(sl["CROWD_F1"]), wk(sl["TREND_LONG"])
    all_weeks = pd.period_range(rc.SEL0.tz_convert(None), rc.END.tz_convert(None), freq="W-FRI")
    cand = {c: {per: np.flatnonzero((D[c]["net"].notna() & (D[c].index.tz_convert(None).to_period("M") == per)).to_numpy()) for per in D[c].index.tz_convert(None).to_period("M").unique()} for c in COINS}
    net_fn = lambda coin, i, side: float(D[coin]["net"].iloc[i])  # noqa: E731
    rows, raw = [], {}
    for k in RULES:
        tr = []
        for c in COINS:
            d = D[c]
            for i in entries(d[f"sig_{k}"], d["expiry"].to_numpy()):
                r = d.iloc[i]
                tr.append(dict(rule=k, coin=c, t=d.index[i], side=1, expiry=r["expiry"], dte=r["T"] * 365, iv=r["iv"], s0=r["s0"], st=r["st"], move=r["st"] / r["s0"] - 1,
                               premium=r["premium"], payoff=r["payoff"], cost=r["cost"], net=r["net"], roi=r["roi"], stress_net=r["stress_net"]))
        g = pd.DataFrame(tr)
        rows.append(g)
        if g.empty:
            raw[k] = dict(p=1.0, mean=0.0, periods=dict(half1=None, half2=None, test=None), stress=0.0, coins={c: None for c in COINS}, random_p=1.0)
            res[k] = dict(trades=0)
            continue
        v = g["net"].to_numpy()
        t_stat = clustered_t(v, week_key(g["t"]))
        masks = dict(half1=g["t"] < rc.HALF, half2=(g["t"] >= rc.HALF) & (g["t"] < rc.SEL1), test=g["t"] >= rc.SEL1)
        mean = lambda m: float(g.loc[m, "net"].mean()) if m.any() else None  # noqa: E731
        rnd = rc.same_month_random(g.to_dict("records"), net_fn, cand, reps=a.reps)
        rnd = rnd[np.isfinite(rnd)]
        weekly = (g.assign(per=pd.DatetimeIndex(g["expiry"]).tz_convert(None).to_period("W-FRI")).groupby("per")["net"].sum() / len(COINS)).reindex(all_weeks, fill_value=0.0)
        eq = np.r_[1.0, (1 + weekly.to_numpy()).cumprod()]
        srt = np.sort(v)[::-1]
        raw[k] = dict(p=float(1 - norm.cdf(t_stat)) if np.isfinite(t_stat) else 1.0, mean=float(v.mean()), periods={n: mean(m) for n, m in masks.items()}, stress=float(g["stress_net"].mean()),
                      coins={c: (float(g.loc[g["coin"] == c, "net"].mean()) if (g["coin"] == c).any() else None) for c in COINS}, random_p=float((rnd >= v.mean()).mean()) if len(rnd) else 1.0)
        pc = lambda x: round(x * 100, 3) if x is not None else None  # noqa: E731
        res[k] = dict(trades=int(len(g)), distinct_weeks=int(len(set(week_key(g["t"])))), mean_net_pct=pc(float(v.mean())), median_net_pct=pc(float(np.median(v))), win=round(float((v > 0).mean()), 3),
                      t_weekly=round(t_stat, 2), p_one_sided=round(raw[k]["p"], 4), premium_pct=pc(float(g["premium"].mean())), payoff_pct=pc(float(g["payoff"].mean())), cost_pct=pc(float(g["cost"].mean())),
                      mean_roi_on_premium_pct=round(float(g["roi"].mean()) * 100, 1), total_roi_on_premium_pct=round(float(g["net"].sum() / (g["premium"] + g["cost"]).sum()) * 100, 1), mean_dte=round(float(g["dte"].mean()), 2), mean_iv=round(float(g["iv"].mean()), 1),
                      period_mean_net_pct={n: pc(x) for n, x in raw[k]["periods"].items()}, period_trades={n: int(m.sum()) for n, m in masks.items()}, coin_mean_net_pct={c: pc(x) for c, x in raw[k]["coins"].items()},
                      stress_mean_net_pct=pc(raw[k]["stress"]), random_mean_net_pct=pc(float(rnd.mean())) if len(rnd) else None, random_p=round(raw[k]["random_p"], 4),
                      best_trade_pct=round(float(v.max()) * 100, 2), worst_trade_pct=round(float(v.min()) * 100, 2), drop_best5_mean_net_pct=pc(float(srt[5:].mean())) if len(srt) > 5 else None,
                      best5_share_of_gross_gain=round(float(srt[:5].sum() / v[v > 0].sum()), 2) if (v > 0).any() else None, skew=round(float(pd.Series(v).skew()), 2),
                      sum_net_pct_1x=round(float(v.sum()) * 100, 1), sharpe_weekly_annual=round(float(weekly.mean() / weekly.std() * math.sqrt(52)), 2) if weekly.std() > 0 else None,
                      max_dd_pct_1x=round(float((eq / np.maximum.accumulate(eq) - 1).min()) * 100, 2), by_year_mean_net_pct={int(y): pc(float(x)) for y, x in g.groupby(g["t"].dt.year)["net"].mean().items()},
                      by_year_trades={int(y): int(x) for y, x in g.groupby(g["t"].dt.year).size().items()},
                      corr_weekly_f1=round(float(weekly.corr(f1w.reindex(all_weeks))), 2), corr_weekly_trend=round(float(weekly.corr(trw.reindex(all_weeks))), 2))
    pd.concat(rows).to_csv(out / "trades.csv", index=False)
    pd.concat([D[c].assign(coin=c)[["coin", "expiry", "T", "iv", "s0", "st", "premium", "payoff", "cost", "net", "stress_net", "buy_over_mark", "P_impulse", "P_funding", "P_volume", "P_ivrv"]] for c in COINS]).to_csv(out / "days.csv")
    q = b.bh({k: v["p"] for k, v in raw.items()})
    commit, dirty = ev._git()
    at = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    for k, v in raw.items():
        r = res[k]
        r["q"] = round(q[k], 4)
        r["status"], r["gates"] = decide(r["trades"], v["mean"], v["p"], q[k], v["periods"], v["stress"], v["coins"], v["random_p"])
        ev.append_ledger(ev.LEDGER, dict(at=at, name=k, family=FAMILY, source="long_volatility", plan=PLAN, code_sha=ev.hashlib.sha256((ev.inspect.getsource(result) + ev.inspect.getsource(signals) + k).encode()).hexdigest()[:16], commit=commit, tool_dirty=dirty,
                                         hold=3, posthoc=False, trades=r["trades"], sharpe=r.get("sharpe_weekly_annual"), p=round(v["p"], 4), q=r["q"], dsr=None, status=r["status"], flags=[]))
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
