"""Forced flows Z1 (option-expiry hedge unwind), Z2 (ETF benchmark window), Z3 (funding-time exit): mechanism regressions + window trades.

Plan: analysis/reports/forced_flow_20261018/PLAN_forced_flow.md (commit e05d940c, written before results).
Prices: P(T) = close of the Binance perp 1h bar that opened at T - 1h (i.e. the price at T). Maker 2 bps / side, taker 10 bps / side.
Usage: python tools/forced_flow.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from gamma_edge import nw_ols  # noqa: E402
from new_data_screen import etf_flows  # noqa: E402

HIST = ROOT / "data/snapshots/refresh_20261014"
EXP = ROOT / "analysis/strategy_factory/ideas/forced_flow_20261018"
SEL0, SEL1, END = (pd.Timestamp(x, tz="UTC") for x in ("2022-03-01", "2025-11-01", "2026-10-14"))
MAKER, TAKER = 0.0004, 0.0020
NY = ZoneInfo("America/New_York")
H = pd.Timedelta(hours=1)


def prices(s):
    k = pd.read_parquet(HIST / f"historical/{s}USDT_1h.parquet", columns=["timestamp", "close", "quote_volume"])
    t = pd.to_datetime(k["timestamp"], utc=True)
    P = pd.Series(k["close"].astype(float).to_numpy(), index=t + H)
    P = P[~P.index.duplicated()].sort_index()
    vol = pd.Series(k["quote_volume"].astype(float).to_numpy(), index=t).groupby(t.dt.floor("D").to_numpy()).sum()
    vol.index = pd.DatetimeIndex(vol.index).tz_convert("UTC") if pd.DatetimeIndex(vol.index).tz else pd.DatetimeIndex(vol.index).tz_localize("UTC")
    return P, vol.shift(1).rolling(30, min_periods=20).median()  # through the previous day


def ret(P, a, b):
    return P.reindex(b).to_numpy() / P.reindex(a).to_numpy() - 1


def z(x, win, minp):
    return (x - x.rolling(win, min_periods=minp).mean()) / x.rolling(win, min_periods=minp).std()


def tclust(r, days):
    d = pd.Series(r).groupby(np.asarray(days)).sum()
    return float(d.mean() / d.std() * math.sqrt(len(d)) * (len(d) / len(r))) if len(d) > 2 and d.std() > 0 else float("nan")


def trade_stats(df, col):
    out = {}
    for name, a, b in (("selection", df.attrs["s0"], SEL1), ("half1", df.attrs["s0"], df.attrs["half"]), ("half2", df.attrs["half"], SEL1), ("test", SEL1, END)):
        x = df[(df["t"] >= a) & (df["t"] < b)]
        r = x[col].dropna()
        if len(r) < 5:
            out[name] = dict(n=len(r))
            continue
        out[name] = dict(n=len(r), gross_bps=round(float(x.loc[r.index, "gross"].mean() * 1e4), 2), maker_bps=round(float(r.mean() * 1e4), 2),
                         taker_bps=round(float((x.loc[r.index, "gross"] - TAKER).mean() * 1e4), 2), t=round(tclust(r.to_numpy(), x.loc[r.index, "t"].dt.floor("D")), 2))
    return out


def mech(df, y, x, periods):
    out = {}
    for name, a, b in periods:
        d = df[(df["t"] >= a) & (df["t"] < b)].dropna(subset=[y, x])
        if len(d) < 30:
            out[name] = dict(n=len(d))
            continue
        bb, tt = nw_ols(d[y].to_numpy(), d[[x]].to_numpy(), 5)
        out[name] = dict(n=len(d), c=round(float(bb[1]), 6), t=round(float(tt[1]), 2))
    return out


def z1():
    res = {}
    for cur in ("BTC", "ETH"):
        P, v30 = prices(cur)
        e = pd.read_parquet(EXP / f"{cur}_expiry_delta.parquet")
        e["day"] = pd.to_datetime(e["day"], utc=True)
        e = e.set_index("day").sort_index()
        t7, t8, t12 = e.index + 7 * H, e.index + 8 * H, e.index + 12 * H
        df = pd.DataFrame(dict(t=e.index, r1=ret(P, t7, t8), r2=ret(P, t8, t12), DN=(e["D"] / v30.reindex(e.index)).to_numpy(),
                               friday=e["friday"].to_numpy()), index=e.index)
        df["zDN"] = z(df["DN"], 90, 60)
        df["gross"] = np.sign(df["DN"]) * df["r1"]
        df["net"] = (df["gross"] - MAKER).where(df["zDN"].abs() >= 1)
        df.attrs.update(s0=SEL0, half=pd.Timestamp("2024-01-01", tz="UTC"))
        per = (("selection", SEL0, SEL1), ("test", SEL1, END))
        res[cur] = dict(mech_window=mech(df, "r1", "DN", per), mech_after=mech(df, "r2", "DN", per),
                        mech_window_friday=mech(df[df.friday], "r1", "DN", per), trade=trade_stats(df, "net"),
                        trade_friday=trade_stats(df.assign(net=df["net"].where(df.friday)), "net"),
                        median_abs_D_musd=round(float(e["D"].abs().median() / 1e6), 1))
    return res


def ny_hour_utc(days, hour):
    return pd.DatetimeIndex([pd.Timestamp(d.year, d.month, d.day, hour, tzinfo=NY).tz_convert("UTC") for d in days])


def z2():
    res = {}
    for cur, kind, s0 in (("BTC", "bitcoin", pd.Timestamp("2024-01-12", tz="UTC")), ("ETH", "ethereum", pd.Timestamp("2024-07-24", tz="UTC"))):
        P, v30 = prices(cur)
        fl = etf_flows(kind)
        fl.index = pd.DatetimeIndex(fl.index).normalize()
        days = fl.index[1:]
        prev = fl.shift(1).iloc[1:] * 1e6  # previous US trading day flow, USD
        Fn = (prev / v30.reindex(days).to_numpy()).to_numpy()
        base = pd.DataFrame(dict(t=days, F=Fn), index=days)
        rows = {}
        for h in range(24):
            a, b = ny_hour_utc(days, h), ny_hour_utc(days, (h + 1) % 24) + (pd.Timedelta(days=1) if h == 23 else pd.Timedelta(0))
            rows[h] = ret(P, a, b)
        base["w"] = rows[15]
        base["after"] = ret(P, ny_hour_utc(days, 16), ny_hour_utc(days, 18))
        base = base[base.index >= s0]
        base["zF"] = z(base["F"], 90, 60)
        base["gross"] = np.sign(base["F"]) * base["w"]
        base["net"] = (base["gross"] - MAKER).where(base["zF"].abs() >= 1)
        base.attrs.update(s0=s0, half=pd.Timestamp("2025-01-01", tz="UTC"))
        per = (("selection", s0, SEL1), ("test", SEL1, END))
        placebo = {}
        for h in range(24):
            d = base.assign(y=rows[h][-len(base):] if False else pd.Series(rows[h], index=days).reindex(base.index).to_numpy())
            placebo[h] = mech(d, "y", "F", per)["selection"].get("t")
        pt = [v for k, v in placebo.items() if k != 15 and v is not None and np.isfinite(v)]
        res[cur] = dict(mech_window=mech(base, "w", "F", per), mech_after=mech(base, "after", "F", per), placebo_t_by_ny_hour=placebo,
                        window_rank_vs_placebo=round(float(np.mean(np.array(pt) < placebo[15])), 3) if placebo[15] is not None else None,
                        trade=trade_stats(base, "net"))
    return res


def z3():
    res = {}
    for s in ("BTC", "ETH", "SOL"):
        P, _ = prices(s)
        pi = pd.read_parquet(HIST / f"futures_context/{s}USDT_premium_index_1h.parquet", columns=["timestamp", "premium_index_close"])
        pt = pd.to_datetime(pi["timestamp"], utc=True)
        prem = pd.Series(pi["premium_index_close"].astype(float).to_numpy(), index=pt)
        prem = prem[~prem.index.duplicated()].sort_index()
        T = pd.date_range(SEL0, END, freq="8h", tz="UTC")
        # bars opening in [T-8h, T-1h) are closed by T-1h
        Pbar = pd.Series([prem.loc[t - 8 * H:t - 2 * H].mean() for t in T], index=T)
        F = Pbar + (0.0001 - Pbar).clip(-0.0005, 0.0005)
        df = pd.DataFrame(dict(t=T, F=F.to_numpy(), pre=ret(P, T - H, T), post=ret(P, T, T + H)), index=T)
        for k in range(2, 7):
            df[f"plc{k}"] = ret(P, T - (k + 1) * H, T - k * H)
        df["zF"] = z(df["F"], 270, 180)
        sig = np.sign(df["F"]).where(df["zF"].abs() >= 1)
        df["gross"] = -sig * df["pre"]
        df["net"] = df["gross"] - MAKER
        post = df.assign(gross=sig * df["post"], net=sig * df["post"] - MAKER)
        df.attrs.update(s0=SEL0, half=pd.Timestamp("2024-01-01", tz="UTC"))
        post.attrs.update(df.attrs)
        per = (("selection", SEL0, SEL1), ("test", SEL1, END))
        res[s] = dict(mech_pre=mech(df, "pre", "F", per), mech_post=mech(df, "post", "F", per),
                      placebo_pre_hours={k: mech(df, f"plc{k}", "F", per)["selection"].get("t") for k in range(2, 7)},
                      trade_pre=trade_stats(df, "net"), trade_post=trade_stats(post, "net"))
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    res = dict(schema_version="forced_flow_v1", plan="analysis/reports/forced_flow_20261018/PLAN_forced_flow.md", Z1=z1(), Z2=z2(), Z3=z3())
    print(json.dumps(res, indent=1, default=str), flush=True)
    (out / "forced_flow.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
