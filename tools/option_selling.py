"""Weekly option selling on Deribit BTC / ETH (plan analysis/reports/option_selling_20261111/PLAN_option_selling.md).
Usage: python tools/option_selling.py OUT_DIR
"""
from __future__ import annotations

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
SPREAD, STRESS_SPREAD, HEDGE_COST = 0.03, 0.06, 0.0005
OTM = 0.07
MIN_WEEKS, P_MAX, Q_MAX = 30, 0.10, 0.20
FAMILY = "option_selling_v1"
PLAN = "analysis/reports/option_selling_20261111/PLAN_option_selling.md"


# ------------------------------------------------------------------ pure parts
def last_marks(trades, expiry):
    """USD mark of each option of the expiry from its last trade in the window: {(kind, strike): (usd price, iv)}."""
    t = trades.sort_values("timestamp")
    out = {}
    for name, g in t.groupby("instrument_name"):
        if mr.expiry_of(name) != expiry:
            continue
        r = g.iloc[-1]
        out[(name.split("-")[3], mr.strike_of(name))] = (float(r["mark_price"]) * float(r["index_price"]), float(r["iv"]) if np.isfinite(r["iv"]) else np.nan)
    return out


def pick(marks, s0, rule):
    """(call strike, put strike) for the rule, or None when the needed marks are missing."""
    calls = {k for kind, k in marks if kind == "C"}
    puts = {k for kind, k in marks if kind == "P"}
    if rule == "SHORT_STRANGLE":
        if not calls or not puts:
            return None
        return min(calls, key=lambda k: abs(k - s0 * (1 + OTM))), min(puts, key=lambda k: abs(k - s0 * (1 - OTM)))
    both = calls & puts
    if not both:
        return None
    k = min(both, key=lambda k: abs(k - s0))
    return k, k


def option_cost(price, s0, spread):
    """Fee plus half spread for selling one option worth `price` USD."""
    return min(FEE * s0, FEE_CAP * price) + spread * price


def settle_cost(payoff, st):
    return min(SETTLE_FEE * st, FEE_CAP * payoff) if payoff > 0 else 0.0


def payoff(kind, strike, st):
    return max(st - strike, 0.0) if kind == "C" else max(strike - st, 0.0)


def straddle_delta(s, k, sigma, t_years):
    """Delta of a long call + long put at the same strike (r = 0)."""
    if t_years <= 0 or sigma <= 0:
        return float(np.sign(s - k))
    d1 = (math.log(s / k) + 0.5 * sigma ** 2 * t_years) / (sigma * math.sqrt(t_years))
    return 2 * norm.cdf(d1) - 1


def hedge_pnl(path, k, sigma, t0_years, step_hours=24, cost=HEDGE_COST):
    """USD result of hedging a SHORT straddle with the underlying along an hourly path (path[0] = entry price, last = settlement).
    Short straddle delta = -straddle_delta, so the hedge holds +straddle_delta units, re-set every `step_hours`."""
    n, pnl, h_prev, h = len(path) - 1, 0.0, 0.0, 0.0
    for i in range(n):
        if i % step_hours == 0:
            h = straddle_delta(path[i], k, sigma, t0_years - i / (365 * 24))
            pnl -= abs(h - h_prev) * path[i] * cost
            h_prev = h
        pnl += h * (path[i + 1] - path[i])
    pnl -= abs(h_prev) * path[-1] * cost  # close the hedge at expiry
    return pnl


def week_result(marks, s0, st, rule, spread=SPREAD, path=None, t0_years=None):
    """Net USD result per one coin of notional, divided by s0. None when the options are missing."""
    ks = pick(marks, s0, "SHORT_STRANGLE" if rule == "SHORT_STRANGLE" else "SHORT_STRADDLE")
    if ks is None:
        return None
    kc, kp = ks
    (pc, ivc), (pp, ivp) = marks[("C", kc)], marks[("P", kp)]
    prem = pc + pp
    pay = payoff("C", kc, st) + payoff("P", kp, st)
    cost = option_cost(pc, s0, spread) + option_cost(pp, s0, spread) + settle_cost(payoff("C", kc, st), st) + settle_cost(payoff("P", kp, st), st)
    hedge = 0.0
    if rule == "HEDGED_STRADDLE":
        sigma = np.nanmean([ivc, ivp]) / 100
        if path is None or not np.isfinite(sigma):
            return None
        hedge = hedge_pnl(path, kc, sigma, t0_years)
    return dict(premium=prem / s0, payoff=pay / s0, cost=cost / s0, hedge=hedge / s0, net=(prem - pay - cost + hedge) / s0, strikes=(kc, kp))


def decide(n, mean_net, p, q, period_means, mean_stress, coin_means):
    gates = dict(min_weeks=n >= MIN_WEEKS, positive_and_significant=mean_net > 0 and p <= P_MAX and q <= Q_MAX, periods_nonnegative=all(v is not None and v >= 0 for v in period_means.values()),
                 spread_stress=mean_stress > 0, coins_nonnegative=all(v is not None and v >= 0 for v in coin_means.values()))
    return ("PAPER-IZLEME" if all(gates.values()) else "RED"), gates


# ------------------------------------------------------------------ study
def read_day(coin, day, cols):
    p = DERIBIT / coin / f"{day.date()}.parquet"
    return pd.read_parquet(p, columns=cols) if p.exists() else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{FAMILY}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; reports are not overwritten")
    import research_core as rc
    import research_eval as ev
    import big_move_study as b
    rc.use_costs("REAL_USDT_BNB")
    L = rc.lab()
    fridays = pd.date_range(rc.SEL0, rc.END - pd.Timedelta(days=7), freq="W-FRI", tz="UTC")
    rows, skipped = [], {c: 0 for c in COINS}
    for coin in COINS:
        perp = L.fr[coin]["close"]
        for f in fridays:
            t_in, expiry = f + pd.Timedelta(hours=10), f + pd.Timedelta(days=7, hours=8)
            d = read_day(coin, f, ["timestamp", "instrument_name", "mark_price", "iv", "index_price"])
            e = read_day(coin, f + pd.Timedelta(days=7), ["timestamp", "index_price"])
            if d is None or e is None:
                skipped[coin] += 1
                continue
            w = d[(d["timestamp"] >= f + pd.Timedelta(hours=8)) & (d["timestamp"] < t_in)]
            sw = e[(e["timestamp"] >= expiry - pd.Timedelta(minutes=30)) & (e["timestamp"] < expiry)]
            if w.empty or sw.empty:
                skipped[coin] += 1
                continue
            s0, st = float(w["index_price"].median()), float(sw["index_price"].mean())
            marks = last_marks(w, expiry)
            hp = perp[(perp.index >= t_in) & (perp.index <= expiry)].to_numpy(float)
            hp = np.r_[hp[:-1], st] if len(hp) > 24 else None
            t0 = (expiry - t_in).total_seconds() / (365 * 86400)
            for rule in ("SHORT_STRADDLE", "SHORT_STRANGLE", "HEDGED_STRADDLE"):
                r = week_result(marks, s0, st, rule, path=hp, t0_years=t0)
                r2 = week_result(marks, s0, st, rule, spread=STRESS_SPREAD, path=hp, t0_years=t0)
                if r is None:
                    skipped[coin] += 1 if rule == "SHORT_STRADDLE" else 0
                    continue
                rows.append(dict(rule=rule, coin=coin, week=f, expiry=expiry, s0=s0, st=st, move=st / s0 - 1, stress_net=r2["net"], **{k: v for k, v in r.items() if k != "strikes"}, k_call=r["strikes"][0], k_put=r["strikes"][1]))
    T = pd.DataFrame(rows)
    T.to_csv(out / "weeks.csv", index=False)
    sl = rc.sleeves()
    wk = lambda x: x.groupby(pd.DatetimeIndex(x.index).to_period("W-FRI")).sum()  # noqa: E731
    f1w, trw = wk(sl["CROWD_F1"]), wk(sl["TREND_LONG"])
    res, raw = dict(schema_version="option_selling_v1", skipped_weeks=skipped, assumptions=dict(spread=SPREAD, stress_spread=STRESS_SPREAD, fee=FEE, settle_fee=SETTLE_FEE, hedge_cost=HEDGE_COST)), {}
    for rule, g in T.groupby("rule"):
        v = g["net"].to_numpy()
        key = (g["week"].dt.tz_convert(None) - pd.Timestamp("2020-01-03")).dt.days // 7
        e_ = (g["net"] - g["net"].mean()).groupby(key.to_numpy()).sum()
        se = math.sqrt(float((e_ ** 2).sum())) / len(g)
        t_stat = float(g["net"].mean() / se) if se > 0 else float("nan")
        weekly = g.groupby("week")["net"].mean()  # equal BTC / ETH notional
        eq = np.r_[1.0, (1 + weekly.to_numpy()).cumprod()]
        masks = dict(half1=g["week"] < rc.HALF, half2=(g["week"] >= rc.HALF) & (g["week"] < rc.SEL1), test=g["week"] >= rc.SEL1)
        mean = lambda m: float(g.loc[m, "net"].mean()) if m.any() else None  # noqa: E731
        per_w = weekly.copy()
        per_w.index = pd.DatetimeIndex(per_w.index).to_period("W-FRI")
        srt = np.sort(v)[::-1]
        raw[rule] = dict(p=float(1 - norm.cdf(t_stat)) if np.isfinite(t_stat) else 1.0, mean=float(v.mean()), periods={k: mean(m) for k, m in masks.items()}, stress=float(g["stress_net"].mean()), coins={c: float(g.loc[g["coin"] == c, "net"].mean()) for c in COINS})
        res[rule] = dict(weeks=int(len(g)), distinct_weeks=int(len(weekly)), mean_net_pct=round(float(v.mean()) * 100, 3), median_net_pct=round(float(np.median(v)) * 100, 3), win=round(float((v > 0).mean()), 3), t_weekly=round(t_stat, 2), p_one_sided=round(raw[rule]["p"], 4),
                         premium_pct=round(float(g["premium"].mean()) * 100, 3), payoff_pct=round(float(g["payoff"].mean()) * 100, 3), cost_pct=round(float(g["cost"].mean()) * 100, 3), hedge_pct=round(float(g["hedge"].mean()) * 100, 3),
                         period_mean_net_pct={k: (round(x * 100, 3) if x is not None else None) for k, x in raw[rule]["periods"].items()}, coin_mean_net_pct={c: round(x * 100, 3) for c, x in raw[rule]["coins"].items()}, stress_mean_net_pct=round(raw[rule]["stress"] * 100, 3),
                         worst_week_pct=round(float(v.min()) * 100, 2), worst_weeks=g.nsmallest(3, "net")[["coin", "week", "move", "net"]].assign(week=lambda x: x["week"].astype(str)).round(4).to_dict("records"), es5_week_pct=round(float(np.sort(v)[: max(1, len(v) // 20)].mean()) * 100, 2),
                         skew=round(float(pd.Series(v).skew()), 2), sharpe_weekly_annual=round(float(weekly.mean() / weekly.std() * math.sqrt(52)), 2), max_dd_pct_1x=round(float((eq / np.maximum.accumulate(eq) - 1).min()) * 100, 2), total_pct_1x=round(float(eq[-1] - 1) * 100, 2),
                         drop_best5_mean_net_pct=round(float(srt[5:].mean()) * 100, 3), by_year_mean_net_pct={int(y): round(float(x) * 100, 3) for y, x in g.groupby(g["week"].dt.year)["net"].mean().items()},
                         corr_weekly_f1=round(float(per_w.corr(f1w.reindex(per_w.index))), 2), corr_weekly_trend=round(float(per_w.corr(trw.reindex(per_w.index))), 2), corr_weekly_move_abs=round(float(g.groupby("week")["net"].mean().corr(g.groupby("week")["move"].apply(lambda m: m.abs().mean()))), 2))
    q = b.bh({k: v["p"] for k, v in raw.items()})
    commit, dirty = ev._git()
    at = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    for k, v in raw.items():
        r = res[k]
        r["q"] = round(q[k], 4)
        r["status"], r["gates"] = decide(r["weeks"], v["mean"], v["p"], q[k], v["periods"], v["stress"], v["coins"])
        ev.append_ledger(ev.LEDGER, dict(at=at, name=k, family=FAMILY, source="volatility_risk_premium", plan=PLAN, code_sha=ev.hashlib.sha256((ev.inspect.getsource(week_result) + k).encode()).hexdigest()[:16], commit=commit, tool_dirty=dirty, hold=7, posthoc=False, trades=r["weeks"], sharpe=r["sharpe_weekly_annual"], p=round(v["p"], 4), q=r["q"], dsr=None, status=r["status"], flags=["NEG_SKEW"] if r["skew"] < 0 else []))
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
