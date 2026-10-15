"""CROWD_MA200 trade-level risk: episode statistics, hard stops from episode entry (WAIT / REENTER), portfolio drawdown ladders.

Plan: analysis/reports/crowd_risk_20261015/PLAN_trade_risk.md (commits 6ff91d7a, 5e27fc24), written before results.
Trade (episode) = consecutive days with the same non-zero side. 5m path, BTC/ETH/SOL, 1/3 each, taker 10 bps/side, funding.
Usage: python tools/crowd_trade_risk.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import crowd_variants as cv  # noqa: E402
import crowd_multicoin as cm  # noqa: E402
import crowd_timestop as ts  # noqa: E402
import combo_context_study as cc  # noqa: E402

COST = cv.COST
START, END = pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2026-10-14", tz="UTC")
STOPS = (None, 0.03, 0.05, 0.08, 0.12)


def run(d, stop, mode):
    close, op, hi, lo = (d[c].to_numpy() for c in ("close", "open", "high", "low"))
    fund, w_all = d["fund"].to_numpy(), d["w"].to_numpy()
    n = len(d)
    ret = np.zeros(n)
    dec = np.flatnonzero((d.index.hour == 0) & (d.index.minute == 0))
    side, entry, stopped, prev = 0.0, np.nan, False, 0.0
    episodes, cur = [], None
    for j, i in enumerate(dec):
        end = dec[j + 1] if j + 1 < len(dec) else n - 1
        tside = float(np.sign(w_all[i]))
        if tside != side:
            if cur is not None:
                episodes.append(cur)
            side, entry, stopped = tside, close[i], False
            cur = dict(start=d.index[i], side=side, entry=entry, pnl=0.0, mae=0.0, days=0, stopped=False, exit=None) if side != 0 else None
        elif side != 0 and stopped and mode == "REENTER":
            episodes.append(cur)
            entry, stopped = close[i], False
            cur = dict(start=d.index[i], side=side, entry=entry, pnl=0.0, mae=0.0, days=0, stopped=False, exit=None)
        h = 0.0 if (side == 0 or stopped) else w_all[i] / 3
        ret[i] -= abs(h - prev) * COST
        if cur is not None:
            cur["pnl"] -= abs(h - prev) * COST
        if h == 0:
            prev = 0.0
            continue
        cur["days"] += 1
        stop_at = None
        if stop is not None:
            lvl = entry * (1 - side * stop)
            seg = lo[i + 1:end + 1] if side > 0 else hi[i + 1:end + 1]
            hit = np.flatnonzero(seg <= lvl) if side > 0 else np.flatnonzero(seg >= lvl)
            if len(hit):
                stop_at = i + 1 + int(hit[0])
        last = stop_at if stop_at is not None else end
        adverse = (lo[i + 1:last + 1].min() / entry - 1) if side > 0 else -(hi[i + 1:last + 1].max() / entry - 1)
        cur["mae"] = min(cur["mae"], float(adverse))
        for b in range(i + 1, last + 1):
            if b == stop_at:
                fill = min(op[b], lvl) if side > 0 else max(op[b], lvl)
                x = h * (fill / close[b - 1] - 1) - abs(h) * COST
            else:
                x = h * (close[b] / close[b - 1] - 1) - h * fund[b]
            ret[b] += x
            cur["pnl"] += x
        if stop_at is not None:
            stopped, prev = True, 0.0
            cur["stopped"], cur["exit"] = True, d.index[stop_at]
        else:
            prev = h
    if cur is not None:
        episodes.append(cur)
    r = pd.Series(ret, index=d.index)
    return r.groupby(r.index.floor("D")).sum(), episodes


def pmetrics(r):
    r = r[(r.index >= START) & (r.index < END)]
    eq = (1 + r).cumprod()
    yrs = len(r) / 365
    t = r[r.index >= cv.TEST[0]]
    return dict(cagr_pct=round(float((eq.iloc[-1] ** (1 / yrs) - 1) * 100), 1), sharpe=round(float(r.mean() / r.std() * math.sqrt(365)), 2),
                max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1), last11m_pct=round(float(((1 + t).prod() - 1) * 100), 1),
                last11m_sharpe=round(float(t.mean() / t.std() * math.sqrt(365)), 2))


def ladder(r, steps):
    """steps: list of (dd_threshold, multiplier) sorted from mildest; shadow-curve drawdown known at previous close."""
    eq = peak = 1.0
    out, mults, missed = [], [], 0.0
    for v in r.to_numpy():
        dd = eq / peak - 1
        m = 1.0
        for thr, mm in steps:
            if dd <= thr:
                m = mm
        out.append(v * m)
        mults.append(m)
        missed += v * (1 - m)
        eq *= 1 + v
        peak = max(peak, eq)
    return pd.Series(out, index=r.index), float(np.mean(np.array(mults) < 1)), missed


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, _ = cc.build()
    data = {s: ts.load(s, frames[s]) for s in cc.SYMBOLS}
    res = dict(schema_version="crowd_trade_risk_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", configs={})
    base_daily = None
    for stop in STOPS:
        for mode in (("WAIT", "REENTER") if stop else ("NONE",)):
            parts, eps = [], []
            for s, d in data.items():
                r, e = run(d, stop, mode)
                parts.append(r)
                for x in e:
                    if START <= x["start"] < END:
                        eps.append(dict(coin=s, **x))
            port = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
            key = f"stop_{int(stop * 100)}pct_{mode}" if stop else "no_stop"
            if stop is None:
                base_daily = port
            E = pd.DataFrame(eps)
            E["pnl_pct_equity"] = E["pnl"] * 100
            st = E["stopped"].mean() if stop else 0.0
            pm = pmetrics(port)
            row = dict(portfolio=pm, trades=int(len(E)), stop_rate=round(float(st), 3),
                       worst_trade_pct_equity=round(float(E["pnl_pct_equity"].min()), 2),
                       trade_p05_pct_equity=round(float(E["pnl_pct_equity"].quantile(.05)), 2))
            if stop is None:
                streak = {}
                for s, g in E.groupby("coin"):
                    best = cur = 0
                    for v in g.sort_values("start")["pnl"]:
                        cur = cur + 1 if v < 0 else 0
                        best = max(best, cur)
                    streak[s] = best
                row.update(days_median=float(E["days"].median()), days_p90=float(E["days"].quantile(.9)), days_max=int(E["days"].max()),
                           hit=round(float((E["pnl"] > 0).mean()), 3), avg_win_pct_equity=round(float(E.loc[E["pnl"] > 0, "pnl_pct_equity"].mean()), 2),
                           avg_loss_pct_equity=round(float(E.loc[E["pnl"] <= 0, "pnl_pct_equity"].mean()), 2),
                           mae_price_pct=dict(p50=round(float(E["mae"].quantile(.5) * 100), 1), p90=round(float(E["mae"].quantile(.1) * 100), 1),
                                              p99=round(float(E["mae"].quantile(.01) * 100), 1), worst=round(float(E["mae"].min() * 100), 1)),
                           max_losing_streak_by_coin=streak,
                           worst5=[dict(coin=x.coin, start=str(x.start.date()), side=x.side, days=int(x.days), pnl_pct_equity=round(float(x.pnl_pct_equity), 2),
                                        mae_price_pct=round(float(x.mae * 100), 1)) for x in E.nsmallest(5, "pnl").itertuples()])
            res["configs"][key] = row
            print(f"{key:22s} trades {row['trades']} stop {row['stop_rate']:.2f} worst trade {row['worst_trade_pct_equity']}% p05 {row['trade_p05_pct_equity']}% | "
                  f"CAGR {pm['cagr_pct']} sh {pm['sharpe']} dd {pm['max_dd_pct']} | 11m {pm['last11m_pct']}% sh {pm['last11m_sharpe']}", flush=True)
            if stop is None:
                print("  episodes:", {k: row[k] for k in ("days_median", "days_p90", "days_max", "hit", "avg_win_pct_equity", "avg_loss_pct_equity", "mae_price_pct",
                                                           "max_losing_streak_by_coin")})
                print("  worst5:", row["worst5"])
    b = res["configs"]["no_stop"]
    for k, v in res["configs"].items():
        if k == "no_stop":
            continue
        v["accepted"] = bool(v["worst_trade_pct_equity"] >= b["worst_trade_pct_equity"] / 2 and v["portfolio"]["sharpe"] >= b["portfolio"]["sharpe"] - 0.1
                             and v["portfolio"]["max_dd_pct"] >= b["portfolio"]["max_dd_pct"])
    # portfolio ladders on the no-stop book
    lad = {}
    vol20 = 0.20 / (base_daily[(base_daily.index >= START) & (base_daily.index < END)].std() * math.sqrt(365))
    for scale_name, sc in (("natural", 1.0), ("vol20", vol20)):
        r = base_daily * sc
        b0 = pmetrics(r)
        lad[scale_name] = dict(none=b0)
        for name, steps in (("LADDER_USER", [(-0.10, 0.5), (-0.12, 0.25), (-0.15, 0.0)]), ("LADDER_SOFT", [(-0.10, 0.5), (-0.20, 0.25)])):
            x, share, missed = ladder(r[(r.index >= START) & (r.index < END)], steps)
            m = pmetrics(x)
            m.update(days_reduced_share=round(share, 3), missed_return_pct=round(missed * 100, 1),
                     accepted=bool(m["max_dd_pct"] >= b0["max_dd_pct"] * 0.75 and m["cagr_pct"] >= b0["cagr_pct"] * 0.8))
            lad[scale_name][name] = m
        print(scale_name, lad[scale_name], flush=True)
    res["ladders"] = lad
    res["accepted_stops"] = [k for k, v in res["configs"].items() if v.get("accepted")]
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_trade_risk.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("accepted stops:", res["accepted_stops"])


if __name__ == "__main__":
    main()
