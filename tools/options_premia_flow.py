"""Options: O1 volatility premium net of real Deribit execution cost and its conditions; O2 option taker flow -> perp return / vol.

Plan: analysis/strategy_factory/ideas/options_premia_flow_20261014/PLAN.md (commit a8b59d14), written before results.
Previously inspected history; descriptive / discovery only. Delta-hedging cost and margin are NOT modelled.
Usage: python tools/options_premia_flow.py OUT_DIR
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import decision_frequency as dfq  # noqa: E402
from relative_pricing import spot, utc  # noqa: E402
from research.validation.research_statistics import adjusted_pvalues  # noqa: E402
from research.validation.staged_gates import newey_west_se  # noqa: E402

OPT = ROOT / "data/snapshots/newtypes_20261013/deribit"
DVOL = ROOT / "data/snapshots/newdata_20261012/deribit"
H = pd.Timedelta(hours=1)
D = pd.Timedelta(days=1)
HALF = pd.Timestamp("2024-07-01", tz="UTC")
LARGE = dict(BTC=25.0, ETH=250.0)
SEED = 20261014
COST = 0.002
MONTHS = dict(JAN=1, FEB=2, MAR=3, APR=4, MAY=5, JUN=6, JUL=7, AUG=8, SEP=9, OCT=10, NOV=11, DEC=12)


# ---------------------------------------------------------------- per-trade greeks
def trades(cur):
    t = pd.read_parquet(OPT / f"{cur}_option_trades_sampled.parquet",
                        columns=["timestamp", "instrument_name", "iv", "index_price", "price", "mark_price", "amount", "direction", "window_start"])
    t["ts"] = pd.to_datetime(t["timestamp"], unit="ms", utc=True)
    parts = t["instrument_name"].astype(str).str.split("-", expand=True)
    exp_str = parts[1].unique()
    emap = {}
    for e in exp_str:
        day, mon, yr = e[:-5], e[-5:-2], e[-2:]
        emap[e] = pd.Timestamp(year=2000 + int(yr), month=MONTHS[mon], day=int(day), hour=8, tz="UTC")
    t["expiry"] = parts[1].map(emap)
    t["K"] = parts[2].astype(float)
    t["cp"] = np.where(parts[3] == "C", 1.0, -1.0)
    T = (t["expiry"] - t["ts"]).dt.total_seconds() / (365 * 86400)
    t = t[T > 1 / (365 * 24)].copy()
    T = T[t.index]
    S, K, sig = t["index_price"].to_numpy(), t["K"].to_numpy(), t["iv"].to_numpy() / 100
    ok = (sig > 0.01) & (sig < 5) & (S > 0)
    t, T, S, K, sig = t[ok], T[ok].to_numpy(), S[ok], K[ok], sig[ok]
    sq = np.sqrt(T)
    d1 = (np.log(S / K) + 0.5 * sig ** 2 * T) / (sig * sq)
    cp = t["cp"].to_numpy()
    t["delta"] = np.where(cp > 0, norm.cdf(d1), norm.cdf(d1) - 1)
    t["vega"] = S * norm.pdf(d1) * sq * 0.01  # USD per 1 vol point per contract
    t["dte"] = T * 365
    t["side"] = np.where(t["direction"].astype(str) == "buy", 1.0, -1.0)
    t["S"] = S
    return t


# ---------------------------------------------------------------- O1
def execution_cost(t):
    a = t[(t["delta"].abs().between(0.25, 0.75)) & t["dte"].between(14, 45) & (t["vega"] > 0)].copy()
    a["half_spread_vol"] = a["side"] * (a["price"] - a["mark_price"]) * a["S"] / a["vega"]
    a["fee_vol"] = np.minimum(0.0003 * a["S"], 0.125 * a["price"] * a["S"]) / a["vega"]
    a["month"] = a["ts"].dt.tz_localize(None).dt.to_period("M")
    m = a.groupby("month").agg(half_spread=("half_spread_vol", "median"), fee=("fee_vol", "median"), n=("half_spread_vol", "size"))
    sells = a[a["side"] < 0].groupby("month")["half_spread_vol"].median()
    m["half_spread_taker_sell"] = sells
    return a, m


def vrp_frame(cur):
    px = spot(cur)
    dv = pd.read_parquet(DVOL / f"{cur}_dvol_1h.parquet", columns=["timestamp", "close"])
    iv = pd.Series(dv["close"].astype(float).to_numpy(), index=utc(dv["timestamp"]) + H).sort_index()
    r2 = (np.log(px).diff() ** 2).fillna(0.0)
    rv_f = np.sqrt(r2[::-1].rolling(720, min_periods=700).sum()[::-1].shift(-1) * 365 / 30) * 100
    rv_p = np.sqrt(r2.rolling(720, min_periods=700).sum() * 365 / 30) * 100
    df = pd.DataFrame(dict(iv=iv.reindex(px.index, method="ffill", limit=2), rv_f=rv_f, rv_p=rv_p))
    df["payoff"] = (df["iv"] ** 2 - df["rv_f"] ** 2) / (2 * df["iv"])
    df["dvol_chg24"] = df["iv"] - df["iv"].shift(24)
    return df


def block_boot_diff(x, mask_hi, mask_lo, rng, draws=500, blk=30):
    n = len(x)
    out = []
    for _ in range(draws):
        st = rng.integers(0, n, int(math.ceil(n / blk)))
        idx = (st[:, None] + np.arange(blk)[None, :]).ravel()[:n] % n
        xi, hi, lo = x[idx], mask_hi[idx], mask_lo[idx]
        if hi.sum() and lo.sum():
            out.append(xi[hi].mean() - xi[lo].mean())
    return np.quantile(out, [0.05, 0.95])


def o1(cur, hf, rng):
    t = trades(cur)
    a, m = execution_cost(t)
    df = vrp_frame(cur)
    d = df[df.index.hour == 0].dropna(subset=["iv", "rv_f", "rv_p", "payoff"]).copy()
    per = d.index.tz_localize(None).to_period("M")
    cost = (m["half_spread"] + m["fee"]).reindex(per).to_numpy()
    d["cost"] = cost
    d = d.dropna(subset=["cost"])
    d["net"] = d["payoff"] - d["cost"]
    d["net_stress"] = d["payoff"] - 2 * d["cost"]
    starts, last = [], None
    for ts in d.index:
        if last is None or ts >= last + pd.Timedelta(days=30):
            starts.append(ts)
            last = ts
    mm = d.loc[starts]

    def st(x, col):
        if len(x) < 3:
            return dict(n=int(len(x)))
        return dict(n=int(len(x)), mean=round(float(x[col].mean()), 2), median=round(float(x[col].median()), 2),
                    positive=round(float((x[col] > 0).mean()), 3), sharpe_per_year=round(float(x[col].mean() / x[col].std() * math.sqrt(12)), 2))
    res = dict(cost_volpts=dict(median_half_spread=round(float(a["half_spread_vol"].median()), 2),
                                median_half_spread_taker_sell=round(float(a.loc[a["side"] < 0, "half_spread_vol"].median()), 2),
                                median_fee=round(float(a["fee_vol"].median()), 2), atm_trades=int(len(a)),
                                by_year={str(y): dict(half_spread=round(float(g["half_spread"].median()), 2), fee=round(float(g["fee"].median()), 2))
                                         for y, g in m.groupby(m.index.year)}),
               monthly_gross=st(mm, "payoff"), monthly_net=st(mm, "net"), monthly_net_stress=st(mm, "net_stress"),
               daily_net_nw_t=round(float(d["net"].mean() / newey_west_se(d["net"].to_numpy(), lags=30)), 2),
               net_by_year={str(y): st(g, "net") for y, g in mm.groupby(mm.index.year)})
    # conditions
    op = pd.read_parquet(OPT / f"{cur}_options_daily.parquet")
    op.index = pd.DatetimeIndex(op.index).tz_convert("UTC").normalize() + D  # day D known at D+1 00:00
    hcur = hf[cur]
    cond = pd.DataFrame(index=d.index)
    cond["skew25"] = op["skew25_30d"].reindex(d.index)
    cond["funding_7d"] = hcur["fund_hourly"].rolling(168, min_periods=100).sum().reindex(d.index)
    cond["crowd_z"] = hcur["crowd_z"].reindex(d.index)
    cond["dvol_chg24"] = d["dvol_chg24"]
    cond["iv_minus_rv_past"] = d["iv"] - d["rv_p"]
    worst = d["net"] <= d["net"].quantile(0.10)
    out = {}
    for c in cond.columns:
        x = cond[c]
        ok = x.notna()
        xs, net = x[ok], d.loc[ok, "net"]
        q1, q2 = xs.quantile(1 / 3), xs.quantile(2 / 3)
        lo, hi = (xs <= q1).to_numpy(), (xs >= q2).to_numpy()
        mid = ~(lo | hi)
        ci = block_boot_diff(net.to_numpy(), hi, lo, rng)
        halves = {}
        for hk, msk in (("half1", xs.index < HALF), ("half2", xs.index >= HALF)):
            n_, l_, h_ = net[msk].to_numpy(), lo[msk], hi[msk]
            halves[hk] = round(float(n_[h_].mean() - n_[l_].mean()), 2) if h_.sum() and l_.sum() else None
        w = worst[ok].to_numpy()
        out[c] = dict(n=int(ok.sum()), low=round(float(net[lo].mean()), 2), mid=round(float(net[mid].mean()), 2), high=round(float(net[hi].mean()), 2),
                      hi_minus_lo=round(float(net[hi].mean() - net[lo].mean()), 2), ci90=[round(float(v), 2) for v in ci], **halves,
                      worst10pct_share=dict(low=round(float(w[lo].mean()), 3), mid=round(float(w[mid].mean()), 3), high=round(float(w[hi].mean()), 3)))
    res["conditions_daily_net"] = out
    return res, t


# ---------------------------------------------------------------- O2
def daily_flow(t, cur, window_hour=None):
    x = t[t["ts"].dt.hour < 23] if window_hour is None else t[t["window_start"].dt.hour == window_hour]
    x = x[x["ts"].dt.hour < 23].copy()
    x["day"] = x["ts"].dt.floor("D")
    x["sd"] = x["side"] * x["amount"] * x["delta"]
    x["ad"] = x["amount"] * x["delta"].abs()
    x["sv"] = x["side"] * x["amount"] * x["vega"]
    x["av"] = x["amount"] * x["vega"]
    g = x.groupby("day")
    f = pd.DataFrame(dict(F1_net_delta=g["sd"].sum() / g["ad"].sum()))
    for name, lo, hi in (("F2_net_vega_short", 0, 7), ("F3_net_vega_mid", 7, 30), ("F4_net_vega_long", 30, 1e9)):
        y = x[(x["dte"] > lo) & (x["dte"] <= hi)].groupby("day")
        f[name] = y["sv"].sum() / y["av"].sum()
    y = x[x["amount"] >= LARGE[cur]].groupby("day")
    f["F5_net_delta_large"] = y["sd"].sum() / y["ad"].sum()
    f.index = f.index + D  # usable at D+1 00:00
    return f


def targets(cur, hcur, iv):
    c = hcur["close"]
    lr = np.log(c).diff()
    out = pd.DataFrame(index=c.index)
    for h in (24, 72):
        out[f"ret_{h}"] = np.log(c.shift(-h) / c)
        out[f"fund_{h}"] = hcur["fund_hourly"].cumsum().shift(-h) - hcur["fund_hourly"].cumsum()
        out[f"dvol_{h}"] = iv.shift(-h) - iv
    rv_next = (lr ** 2)[::-1].rolling(72).sum()[::-1].shift(-1)
    rv_prev = (lr ** 2).rolling(72).sum()
    out["rv_ratio_72"] = np.log(rv_next / rv_prev)
    out["iv_minus_rv_past"] = iv - np.sqrt((lr ** 2).rolling(720).sum() * 365 / 30) * 100
    out["dvol_chg24"] = iv - iv.shift(24)
    return out


TARGETS = dict(ret_24=24, ret_72=72, dvol_24=24, dvol_72=72, rv_ratio_72=72)
CONTROLS = ("funding", "oi_24h", "flow_24h", "crowd_z", "mom_24h")


def ic_boot(g, feat, tgt, rng, step, draws=500):
    g = g[[feat, tgt]].dropna().iloc[::step]
    if len(g) < 30:
        return None, None
    est = g[feat].rank().corr(g[tgt].rank())
    n = len(g)
    blk = max(2, 30 // step)
    bs = []
    for _ in range(draws):
        st = rng.integers(0, n, int(math.ceil(n / blk)))
        idx = (st[:, None] + np.arange(blk)[None, :]).ravel()[:n] % n
        x = g.iloc[idx]
        bs.append(x[feat].rank().corr(x[tgt].rank()))
    return float(est), np.array(bs)


def incremental_t(g, feat, tgt, controls, rng, step, draws=300):
    cols = [feat, *controls]
    g = g[cols + [tgt]].dropna().iloc[::step]
    if len(g) < 60:
        return None
    Z = (g - g.mean()) / g.std()
    X = np.column_stack([np.ones(len(Z)), Z[cols].to_numpy()])
    y = Z[tgt].to_numpy()
    b = np.linalg.lstsq(X, y, rcond=None)[0][1]
    n = len(g)
    blk = max(2, 30 // step)
    bs = []
    for _ in range(draws):
        st = rng.integers(0, n, int(math.ceil(n / blk)))
        idx = (st[:, None] + np.arange(blk)[None, :]).ravel()[:n] % n
        bs.append(np.linalg.lstsq(X[idx], y[idx], rcond=None)[0][1])
    se = float(np.std(bs, ddof=1))
    return dict(beta=round(float(b), 4), t=round(float(b / se), 2) if se > 0 else None, n=int(n))


def econ(g, feat, tgt, direction, step):
    h = TARGETS[tgt]
    pct = g[feat].rolling(365, min_periods=90).rank(pct=True)
    pos = np.where(pct >= 2 / 3, 1.0, np.where(pct <= 1 / 3, -1.0, 0.0)) * direction
    x = pd.DataFrame(dict(pos=pos, fwd=g[tgt], fund=g[f"fund_{h}"]), index=g.index).dropna().iloc[::step]
    x = x[x["pos"] != 0]
    if len(x) < 10:
        return dict(trades=int(len(x)))
    net = x["pos"] * (np.exp(x["fwd"]) - 1) - COST - x["pos"] * x["fund"]
    return dict(trades=int(len(x)), net_bps=round(float(net.mean() * 1e4), 1), half2_net_bps=round(float(net[net.index >= HALF].mean() * 1e4), 1))


def o2(cur, t, hcur, rng):
    dv = pd.read_parquet(DVOL / f"{cur}_dvol_1h.parquet", columns=["timestamp", "close"])
    iv = pd.Series(dv["close"].astype(float).to_numpy(), index=utc(dv["timestamp"]) + H).sort_index().reindex(hcur.index, method="ffill", limit=2)
    tg = targets(cur, hcur, iv)
    base = pd.concat([hcur[list(CONTROLS)], tg], axis=1)
    base = base[base.index.hour == 0].replace([np.inf, -np.inf], np.nan)
    flows = {"all": daily_flow(t, cur)}
    for wh in (0, 8, 16):
        flows[wh] = daily_flow(t, cur, wh)
    g = base.join(flows["all"], how="inner").replace([np.inf, -np.inf], np.nan)
    res = {}
    for feat in flows["all"].columns:
        for tgt, h in TARGETS.items():
            step = h // 24
            est, bs = ic_boot(g, feat, tgt, rng, step)
            if est is None:
                continue
            gg = g[[feat, tgt]].dropna().iloc[::step]
            halves = {k: round(float(x[feat].rank().corr(x[tgt].rank())), 4) for k, x in (("half1", gg[gg.index < HALF]), ("half2", gg[gg.index >= HALF]))}
            ctrl = list(CONTROLS) + (["iv_minus_rv_past", "dvol_chg24"] if not tgt.startswith("ret") else [])
            win_ic = {}
            for wh in (0, 8, 16):
                gw = base.join(flows[wh][[feat]], how="inner")[[feat, tgt]].dropna().iloc[::step]
                win_ic[f"w{wh:02d}"] = round(float(gw[feat].rank().corr(gw[tgt].rank())), 4) if len(gw) > 30 else None
            se = float(bs.std(ddof=1))
            cell = dict(ic=round(est, 4), ci90=[round(float(np.quantile(bs, .05)), 4), round(float(np.quantile(bs, .95)), 4)],
                        p=float(2 * norm.sf(abs(est / se))) if se > 0 else 1.0, n=int(len(gg)), **halves, by_window=win_ic,
                        incremental=incremental_t(g, feat, tgt, ctrl, rng, step))
            if tgt.startswith("ret"):
                direction = np.sign(halves["half1"]) or 1.0
                cell["economics"] = econ(g, feat, tgt, direction, step)
            res[f"{feat}|{tgt}"] = cell
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    hf = {c: dfq.hourly(c) for c in ("BTC", "ETH")}
    res = dict(schema_version="options_premia_flow_v1", plan_commit="a8b59d14", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", O1={}, O2={})
    for cur in ("BTC", "ETH"):
        r, t = o1(cur, hf, rng)
        res["O1"][cur] = r
        print(cur, "O1 done", flush=True)
        res["O2"][cur] = o2(cur, t, hf[cur], rng)
        print(cur, "O2 done", flush=True)
    keys = [(c, k) for c in res["O2"] for k in res["O2"][c]]
    q = adjusted_pvalues({f"{c}|{k}": res["O2"][c][k]["p"] for c, k in keys}, method="BH")
    for c, k in keys:
        res["O2"][c][k]["q_bh"] = round(float(q[f"{c}|{k}"]), 4)
    prom = []
    for k in res["O2"]["BTC"]:
        cells = [res["O2"][c].get(k) for c in ("BTC", "ETH")]
        if any(v is None for v in cells):
            continue
        ok = True
        signs = set()
        for v in cells:
            sig = v["ci90"][0] > 0 or v["ci90"][1] < 0
            same = np.sign(v["half1"]) == np.sign(v["half2"]) == np.sign(v["ic"])
            inc = v["incremental"] and v["incremental"]["t"] is not None and abs(v["incremental"]["t"]) >= 2
            wins = all(w is not None and np.sign(w) == np.sign(v["ic"]) for w in v["by_window"].values())
            econ_ok = ("economics" not in v) or ((v["economics"].get("net_bps") or -1) > 0)
            ok &= bool(sig and same and inc and v["q_bh"] <= 0.10 and wins and econ_ok)
            signs.add(np.sign(v["ic"]))
        if ok and len(signs) == 1:
            prom.append(k)
    res["O2_promising"] = prom
    out.mkdir(parents=True, exist_ok=True)
    (out / "options_premia_flow.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    for cur in ("BTC", "ETH"):
        o = res["O1"][cur]
        print(cur, "cost", o["cost_volpts"], "\n gross", o["monthly_gross"], "\n net", o["monthly_net"], "\n stress", o["monthly_net_stress"], "\n nw_t", o["daily_net_nw_t"])
        print(" by year", o["net_by_year"])
        for k, v in o["conditions_daily_net"].items():
            print("  cond", k, v)
    for cur in ("BTC", "ETH"):
        print("== O2", cur)
        for k, v in res["O2"][cur].items():
            inc = v["incremental"] or {}
            print(f"  {k:28s} ic {v['ic']:+.3f} ci {v['ci90']} h {v['half1']:+.3f}/{v['half2']:+.3f} win {v['by_window']} inc_t {inc.get('t')} q {v['q_bh']} econ {v.get('economics')}")
    print("promising", prom)


if __name__ == "__main__":
    main()
