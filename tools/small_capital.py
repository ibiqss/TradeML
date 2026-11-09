"""CROWD at small capital under real lot limits, with the disaster stop on the 5m path (plan analysis/reports/small_capital_20261109/PLAN_small_capital.md).
Usage: python tools/small_capital.py OUT_DIR [EQUITY]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import research_core as rc  # noqa: E402
from gate_reeval import paired_gain  # noqa: E402

LOT = dict(BTC=(74.17, 50.0), ETH=(2.10, 20.0), SOL=(0.86, 5.0))  # one lot and minimum notional in USD, Binance 2026-11-09
STOP_FEE = rc.COST_PROFILES["REAL_USDT_BNB"]["taker_side"]
HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
UNIVERSES = dict(ALL=("BTC", "ETH", "SOL"), ETH_SOL=("ETH", "SOL"))
DEFAULT = "F1|4s|ALL"


def real_w(w, s, eq):
    """Weight in full-size units after crowd_live's rounding: nearest lot, zero under the minimum notional or above twice the target."""
    lot, mn = LOT[s]
    out = []
    for x in w.to_numpy():
        n = abs(x) / 3 * eq
        q = np.floor(n / lot + 0.5) * lot
        out.append(0.0 if q < mn or q > 2 * n else np.sign(x) * q * 3 / eq)
    return pd.Series(out, index=w.index)


def stops(f, m5, pos_d, k):
    """{decision day: (hourly row of the bar holding the trigger, fill)} on the 5m bars of [D, D + 24h)."""
    cd = f["close"].reindex(pos_d.index)
    sig = cd.pct_change(fill_method=None).rolling(60, min_periods=30).std()
    t, o, h, l = m5.index, m5["open"].to_numpy(), m5["high"].to_numpy(), m5["low"].to_numpy()
    out = {}
    for D, p in pos_d[pos_d != 0].items():
        P, s_ = cd.get(D), sig.get(D)
        if not (np.isfinite(P) and np.isfinite(s_)):
            continue
        a, b = t.searchsorted(D), t.searchsorted(D + DAY)
        trig = P * (1 - k * s_) if p > 0 else P * (1 + k * s_)
        hit = np.flatnonzero(l[a:b] <= trig) if p > 0 else np.flatnonzero(h[a:b] >= trig)
        if len(hit):
            i = a + hit[0]
            out[D] = (t[i].floor("h") + HOUR, min(o[i], trig) if p > 0 else max(o[i], trig))
    return out


def book(f, w, win, m5, k):
    """crowd_economics.coin_book (maker model, coefficient 1/3) with the stop: flat after the trigger, the next decision enters from flat."""
    pos_d = (w / 3).fillna(0.0)
    hit = stops(f, m5, pos_d, k) if k else {}
    held = pos_d.reindex(f.index).ffill().fillna(0.0).shift(1).fillna(0.0)
    ret, fund, prev = f["close"].pct_change(fill_method=None).fillna(0.0), f["fund_hourly"].copy(), f["close"].shift(1)
    extra = pd.Series(0.0, index=f.index)
    for D, (T, px) in hit.items():
        if T in ret.index:
            ret.loc[T], fund.loc[T] = px / prev.loc[T] - 1, 0.0
            extra.loc[T] = abs(pos_d[D]) * STOP_FEE
        held[(f.index > T) & (f.index <= D + DAY)] = 0.0
    r = held * ret - held * fund - extra
    before = pos_d.shift(1).fillna(0.0)
    if hit:
        before[before.index.isin([D + DAY for D in hit])] = 0.0
    d = (pos_d - before).to_numpy()
    P = f["close"].reindex(pos_d.index).to_numpy()
    ent = win.reindex(pos_d.index)
    filled = np.where(d > 0, ent["fmin"].to_numpy() < P * (1 - ce.THROUGH), ent["fmax"].to_numpy() > P * (1 + ce.THROUGH))
    slip = np.where(np.isfinite(ent["c60"].to_numpy()), d * (ent["c60"].to_numpy() / P - 1), 0.0)
    c = pd.Series(np.where(d == 0, 0.0, np.where(filled, np.abs(d) * ce.MAKER, np.abs(d) * ce.FALLBACK + slip)), index=pos_d.index)
    c.index = c.index + HOUR
    r = r - c.reindex(f.index).fillna(0.0)
    return r.groupby(r.index.floor("D")).sum(), len(hit)


def stats(x):
    eq = (1 + x).cumprod()
    return dict(sharpe=round(rc.sharpe(x), 2), selection=round(rc.sharpe(x[x.index < rc.SEL1]), 2), test=round(rc.sharpe(x[x.index >= rc.SEL1]), 2),
                annual_pct=round(float(eq.iloc[-1] ** (365 / len(x)) - 1) * 100, 1), max_dd_pct=round(float((eq / eq.cummax() - 1).min()) * 100, 1),
                worst_day_pct=round(float(x.min()) * 100, 1))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    eq = float(sys.argv[2]) if len(sys.argv) > 2 else 200.0
    rc.use_costs("REAL_USDT_BNB")
    L = rc.lab()
    m5 = {}
    for s in ca.REF:
        d = pd.read_parquet(ROOT / f"data/snapshots/refresh_20261014/historical/{s}USDT_5m.parquet", columns=["timestamp", "open", "high", "low"])
        d.index = pd.to_datetime(d["timestamp"], utc=True)
        m5[s] = d.sort_index()
    series, res = {}, dict(schema_version="small_capital_v1", equity=eq, lot=LOT, settings={})
    for leg, th in (("F1", 0.75), ("A", 0.5)):
        for k in (None, 4.0, 6.0):
            for uni, coins in UNIVERSES.items():
                parts, n = [], 0
                for s in ca.REF:
                    f = L.fr[s]
                    w = L.w[s].fillna(0.0).where(f["z24"].reindex(L.days).abs() >= th, 0.0)
                    w = real_w(w, s, eq) if s in coins else w * 0
                    b, h = book(f, w, L.wins[s], m5[s], k)
                    parts.append(s20.win(b, sr.START, sr.END))
                    n += h
                x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
                x = x[(x.index >= rc.SEL0) & (x.index < rc.END)]
                stop_name = "none" if k is None else f"{k:g}s"
                name = f"{leg}|{stop_name}|{uni}"
                series[name] = x
                res["settings"][name] = dict(**stats(x), stops=n)
                print(name, res["settings"][name], flush=True)
    base = series[DEFAULT]
    sel = base.index < rc.SEL1
    for name, x in series.items():
        if name != DEFAULT:
            g = paired_gain(base.to_numpy(), x.reindex(base.index).fillna(0.0).to_numpy())
            res["settings"][name]["vs_default"] = dict(**g, selection=round(rc.sharpe(x[sel]) - rc.sharpe(base[sel]), 3), test=round(rc.sharpe(x[~sel]) - rc.sharpe(base[~sel]), 3))
            print(name, res["settings"][name]["vs_default"], flush=True)
    (out / "small_capital.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
