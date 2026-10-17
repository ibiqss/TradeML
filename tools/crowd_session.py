"""Session hypothesis (hour-of-day profile, where CROWD earns), OI-confirmed event entries, and the crossing-hour filter on CROWD.

Plan: analysis/reports/crowd_risk_20261015/PLAN_session.md (written before results).
Usage: python tools/crowd_session.py OUT_DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_anatomy as an  # noqa: E402
import crowd_context_all as ca  # noqa: E402
import crowd_economics as ce  # noqa: E402
import crowd_serious20 as s20  # noqa: E402
import crowd_stack_robust as sr  # noqa: E402
import crowd_variants as cv  # noqa: E402
import options_edge as oe  # noqa: E402

H = pd.Timedelta(hours=1)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    lab = sr.Lab()
    grid, days = lab.grid, lab.days
    M = lab.p3(1, 0, 0, 0)
    msel = M[M.index < s20.SEL1]
    mh = (oe.sh(msel[msel.index < oe.HALF]), oe.sh(msel[msel.index >= oe.HALF]))
    Mp = s20.periods(M)
    res = dict(schema_version="crowd_session_v1", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", M=Mp)
    win = (grid >= sr.START) & (grid < sr.END)
    # A — session profile and where CROWD earns
    prof, earn = {}, pd.Series(0.0, index=range(24))
    for s in ca.REF:
        f = lab.fr[s]
        r = f["close"].pct_change(fill_method=None)
        k = pd.read_parquet(ca.REFSNAP / f"historical/{s}USDT_1h.parquet", columns=["timestamp", "quote_volume"])
        k.index = pd.to_datetime(k["timestamp"], utc=True) + H
        qv = k[~k.index.duplicated(keep="last")]["quote_volume"].reindex(grid)
        d = pd.DataFrame(dict(r=r, a=r.abs(), q=qv, hour=grid.hour, year=grid.year))[win]
        g = d.groupby("hour")
        prof[s] = dict(mean_ret_bps=(g["r"].mean() * 1e4).round(2).to_dict(), mean_abs_bps=(g["a"].mean() * 1e4).round(1).to_dict(),
                       volume_share_pct=(g["q"].sum() / d["q"].sum() * 100).round(2).to_dict(),
                       mean_ret_bps_by_year={str(y): (d[d["year"] == y].groupby("hour")["r"].mean() * 1e4).round(1).to_dict() for y in range(2022, 2027)})
        pos = (lab.w[s] / 3).reindex(grid).ffill().fillna(0.0)
        held = pos.shift(1).fillna(0.0)
        pnl = (held * r.fillna(0.0) - held * f["fund_hourly"])[win]
        earn = earn.add(pnl.groupby(pnl.index.hour).sum(), fill_value=0.0)
    res["profile"] = prof
    res["crowd_pnl_share_by_hour_pct"] = (earn / earn.sum() * 100).round(1).to_dict()
    us = [h for h in range(13, 21)]
    print("CROWD gross PnL share by UTC hour (%):", res["crowd_pnl_share_by_hour_pct"], flush=True)
    print("share earned 13-20 UTC (US session):", round(float(earn[us].sum() / earn.sum() * 100), 1), "% of PnL in", len(us), "of 24 hours", flush=True)
    for s in ca.REF:
        print(s, "mean |ret| bps by hour:", prof[s]["mean_abs_bps"], flush=True)
        print(s, "mean ret bps by hour:", prof[s]["mean_ret_bps"], flush=True)
    # events (anatomy definition)
    ev_rows = []
    for s in ca.REF:
        f = lab.fr[s]
        z24 = f["global_ls_z"].rolling(24, min_periods=12).mean().to_numpy()
        oi, _ = an.hourly(s, grid, f)
        wh = pd.Series(np.asarray(lab.base(f)), index=grid)  # CROWD_MA200 weight at every hour (sign = our side, 0.5 against trend)
        last = {1: -10**9, -1: -10**9}
        for i in range(25, len(grid) - 40):
            for cs in (1, -1):
                th = 0.5 * cs
                cr = (z24[i] > th >= z24[i - 1]) if cs > 0 else (z24[i] < th <= z24[i - 1])
                if cr and i - last[cs] >= 72:
                    last[cs] = i
                    ev_rows.append(dict(coin=s, i=i, t=grid[i], cs=cs, w=float(wh.iloc[i]), oi_up6=bool(oi.iloc[i + 6] > oi.iloc[i]) if np.isfinite(oi.iloc[i + 6]) and np.isfinite(oi.iloc[i]) else False))
    ev = pd.DataFrame(ev_rows)

    def event_book(delay, need_oi):
        parts = []
        for s in ca.REF:
            e = ev[(ev["coin"] == s)].sort_values("i")
            pts, busy_until = {}, None
            for r in e.itertuples():
                if r.w == 0 or (need_oi and not r.oi_up6):
                    continue
                t0 = r.t + pd.Timedelta(hours=delay)
                if busy_until is not None and t0 < busy_until:
                    continue
                pts[t0] = r.w
                pts[t0 + pd.Timedelta(hours=24)] = 0.0
                busy_until = t0 + pd.Timedelta(hours=24)
            w = pd.Series(pts).sort_index()
            w = w[~w.index.duplicated(keep="first")]
            n, _, _ = ce.coin_book(lab.fr[s], w, pd.Series(1 / 3, index=w.index), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        return pd.concat(parts, axis=1).fillna(0).sum(axis=1).reindex(M.index).fillna(0.0)

    res["events_B"] = {}
    for name, dl, need in (("B0_now", 0, False), ("B6", 6, False), ("B6_OI", 6, True)):
        x = event_book(dl, need)
        p = s20.periods(x)
        res["events_B"][name] = dict(**p, corr_with_M=round(float(x.corr(M)), 2), yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
        print(f"{name:7s} sel sh {p['selection'].get('sharpe')} tot {p['selection'].get('total_pct')}% | 11m sh {p['test'].get('sharpe')} tot {p['test'].get('total_pct')}% "
              f"| corr M {res['events_B'][name]['corr_with_M']} | {res['events_B'][name]['yearly']}", flush=True)
    b6, b6oi = res["events_B"]["B6"], res["events_B"]["B6_OI"]
    res["B_accepted"] = bool(b6oi["selection"]["sharpe"] >= b6["selection"]["sharpe"] + 0.2 and b6oi["test"]["sharpe"] >= b6["test"]["sharpe"] + 0.2
                             and b6oi["selection"]["sharpe"] >= 1.0 and b6oi["test"]["sharpe"] >= 1.0)
    print("B accepted", res["B_accepted"], flush=True)
    # C — crossing-hour filter on M
    res["filter_C"] = {}
    for name, bad_mult in (("C_SOFT", 0.5), ("C_HARD", 0.0)):
        parts = []
        for s in ca.REF:
            e = ev[ev["coin"] == s][["t", "cs"]]
            hour_of_cross = {1: pd.Series(np.nan, index=days), -1: pd.Series(np.nan, index=days)}
            for cs in (1, -1):
                ts = e[e["cs"] == cs]["t"]
                ser = pd.Series(ts.dt.hour.to_numpy(), index=pd.DatetimeIndex(ts))
                hour_of_cross[cs] = ser.reindex(ser.index.union(days)).ffill().reindex(days)
            side = np.sign(lab.w[s])
            hc = pd.Series(np.where(side < 0, hour_of_cross[1], np.where(side > 0, hour_of_cross[-1], np.nan)), index=days)  # we short when the crowd is long
            mult = pd.Series(np.where((hc >= 4) & (hc < 12), bad_mult, 1.0), index=days)
            n, _, _ = ce.coin_book(lab.fr[s], lab.w[s] * mult, pd.Series(1 / 3, index=days), "maker", lab.wins.get(s))
            parts.append(s20.win(n, sr.START, sr.END))
        x = pd.concat(parts, axis=1).fillna(0).sum(axis=1)
        x = x * (msel.std() / x[x.index < s20.SEL1].std())
        p = s20.periods(x)
        sel = x[x.index < s20.SEL1]
        h = (oe.sh(sel[sel.index < oe.HALF]), oe.sh(sel[sel.index >= oe.HALF]))
        ok = bool(p["selection"]["sharpe"] >= Mp["selection"]["sharpe"] + 0.05 and p["test"]["sharpe"] >= Mp["test"]["sharpe"] + 0.05 and h[0] >= mh[0] and h[1] >= mh[1])
        res["filter_C"][name] = dict(**p, halves=[round(v, 2) for v in h], accepted=ok, yearly={str(y): round(oe.sh(x[x.index.year == y]), 2) for y in range(2022, 2027)})
        print(f"{name} sel {p['selection']['sharpe']} (h {res['filter_C'][name]['halves']}) 11m {p['test']['sharpe']} dd {p['selection']['max_dd_pct']} | accepted {ok} | {res['filter_C'][name]['yearly']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_session.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
