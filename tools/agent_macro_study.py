"""Macro event days (FOMC, CPI) study for BTC/ETH/SOL perps.

Plan: analysis/strategy_factory/ideas/agent_macro_20261013/PLAN.md (written before any outcome). Exploration only.
Calendar: data/snapshots/macro_events_20261013/events.csv (tools/agent_macro_calendar.py).

Usage: python tools/agent_macro_study.py OUT_DIR
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import crowd_basket as cb  # noqa: E402

H1h = pd.Timedelta(hours=1)
PERIODS = {"selection": ("2022-03-01", "2025-11-01"), "test_11m": ("2025-11-01", "2026-10-11"), "last_3m": ("2026-07-11", "2026-10-11")}
PERIODS = {k: (pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")) for k, (a, b) in PERIODS.items()}
COST = 0.001
PLAN = ROOT / "analysis/strategy_factory/ideas/agent_macro_20261013/PLAN.md"
EVENTS = ROOT / "data/snapshots/macro_events_20261013/events.csv"


def period_of(t):
    for k in ("selection", "test_11m"):
        a, b = PERIODS[k]
        if a <= t < b:
            return k
    return None


def load_events():
    ev = pd.read_csv(EVENTS)
    ev["R"] = pd.to_datetime(ev["release_utc"], utc=True)
    ev["E0"] = (ev["R"] - pd.Timedelta(minutes=1)).dt.floor("h")
    return ev


class Coin:
    def __init__(self, f):
        self.f = f
        self.c = f["close"]
        self.fund = f["fund_hourly"]
        self.cumfund = self.fund.cumsum()
        lr = np.log(self.c).diff()
        self.sig = lr.rolling(720, min_periods=360).std()
        self.z24 = f["global_ls_z"].rolling(24, min_periods=12).mean()

    def px(self, t):
        return self.c.get(t, np.nan)

    def net(self, t, side, H):
        t1 = t + pd.Timedelta(hours=H)
        p0, p1 = self.px(t), self.px(t1)
        if not (np.isfinite(p0) and np.isfinite(p1)) or side == 0:
            return np.nan
        fsum = self.cumfund.get(t1, np.nan) - self.cumfund.get(t, np.nan)
        return side * (p1 / p0 - 1) - 2 * COST - side * fsum


def signals(coins, ev, rule, **kw):
    """List of trades dict(event_date, kind, coin, t, side, H)."""
    out = []
    for _, e in ev.iterrows():
        E0 = e["E0"]
        for s, co in coins.items():
            side, t, H = rule(co, E0, **kw)
            if side:
                out.append(dict(event_date=e["event_date"], kind=e["kind"], coin=s, t=t, side=side, H=H))
    return out


def rule_h1(co, E0, thr=1.0, H=48, sig="z24"):
    x = co.z24.get(E0, np.nan) if sig == "z24" else co.f["funding_z"].get(E0, np.nan)
    if not np.isfinite(x):
        return 0, E0, H
    return (-1 if x > thr else 1 if x < -thr else 0), E0, H


def first_move(co, E0, k):
    return co.px(E0 + pd.Timedelta(hours=k)) / co.px(E0) - 1


def rule_h2(co, E0, k=2, H=48):
    m = first_move(co, E0, k)
    return (int(np.sign(m)) if np.isfinite(m) else 0), E0 + pd.Timedelta(hours=k), H


def rule_h3(co, E0, k=2, H=24, thr=1.5):
    m, sg = first_move(co, E0, k), co.sig.get(E0, np.nan)
    if not (np.isfinite(m) and np.isfinite(sg)) or abs(m) < thr * sg * math.sqrt(k) or m == 0:
        return 0, E0 + pd.Timedelta(hours=k), H
    return -int(np.sign(m)), E0 + pd.Timedelta(hours=k), H


def event_stats(trades, coins):
    rows = []
    for tr in trades:
        n = coins[tr["coin"]].net(tr["t"], tr["side"], tr["H"])
        if np.isfinite(n):
            rows.append(dict(tr, net=n, period=period_of(tr["t"]), last3=tr["t"] >= PERIODS["last_3m"][0]))
    d = pd.DataFrame(rows)
    res = {}
    if d.empty:
        return res, d

    def summ(x):
        if len(x) == 0:
            return dict(n=0)
        t = cc.clustered_t(x["net"].to_numpy(), pd.Index(x["event_date"].to_numpy())) if len(x) >= 3 else None
        return dict(n=int(len(x)), events=int(x["event_date"].nunique()), mean_net_bps=round(float(x["net"].mean() * 1e4), 1),
                    t_clustered=None if t is None else round(t, 2), hit=round(float((x["net"] > 0).mean()), 3),
                    long_share=round(float((x["side"] > 0).mean()), 3))
    for p in ("selection", "test_11m"):
        x = d[d["period"] == p]
        res[p] = summ(x)
        res[p]["by_kind"] = {k: summ(x[x["kind"] == k]) for k in ("FOMC", "CPI")}
    res["last_3m"] = summ(d[d["last3"]])
    return res, d


def book(trades, coins, grid):
    parts = []
    for s, co in coins.items():
        pos = pd.Series(0.0, index=grid)
        for tr in sorted((t for t in trades if t["coin"] == s), key=lambda r: r["t"]):
            pos.loc[tr["t"] + H1h: tr["t"] + pd.Timedelta(hours=tr["H"])] = float(tr["side"])
        pos = pos / 3
        ret = co.c.pct_change().fillna(0.0)
        parts.append(pos * ret - pos.diff().abs().fillna(pos.abs()) * COST - pos * co.fund)
    p = pd.concat(parts, axis=1).sum(axis=1)
    return p.groupby(p.index.floor("D")).sum()


def metrics(d, key):
    a, b = PERIODS[key]
    x = d[(d.index >= a) & (d.index < b)]
    eq = (1 + x).cumprod()
    sd = x.std()
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), sharpe=round(float(x.mean() / sd * math.sqrt(365)), 2) if sd > 0 else None,
                max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1), active_days=int((x != 0).sum()))


def all_metrics(d):
    return {k: metrics(d, k) for k in PERIODS}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    frames, grid = cc.build()
    coins = {s: Coin(frames[s]) for s in cc.SYMBOLS}
    ev = load_events()
    ev = ev[ev["E0"] >= PERIODS["selection"][0]].reset_index(drop=True)
    sel_ev, test_ev = ev[ev["E0"] < PERIODS["selection"][1]], ev[ev["E0"] >= PERIODS["selection"][1]]
    res = dict(schema_version="agent_macro_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
               plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
               events_sha256=hashlib.sha256(EVENTS.read_bytes()).hexdigest(),
               event_counts=dict(selection=sel_ev["kind"].value_counts().to_dict(), test_11m=test_ev["kind"].value_counts().to_dict(),
                                 last_3m=ev[ev["E0"] >= PERIODS["last_3m"][0]]["kind"].value_counts().to_dict()))
    print("event counts", res["event_counts"], flush=True)

    # Descriptive: |first 2h move| on event days vs same E0 hour on non-event days
    ev_days = set(pd.to_datetime(ev["event_date"]).dt.date)
    near = {d + pd.Timedelta(days=k) for d in pd.to_datetime(ev["event_date"]) for k in range(-3, 4)}
    near = {x.date() for x in near}
    desc = {}
    for s, co in coins.items():
        m2 = (co.c.shift(-2) / co.c - 1).abs()
        evm = [m2.get(t, np.nan) for t in ev["E0"]]
        ctl = m2[(m2.index.hour.isin([12, 17])) & ~pd.Index(m2.index.date).isin(near) & (m2.index >= PERIODS["selection"][0])]
        desc[s] = dict(event_abs_move_2h_bps=round(float(np.nanmean(evm) * 1e4), 1), control_abs_move_2h_bps=round(float(ctl.mean() * 1e4), 1))
    res["descriptive_abs_first2h"] = desc
    print("descriptive", desc, flush=True)

    # Basket A+B+C
    lib = pd.read_parquet(ROOT / "analysis/strategy_factory/ideas/strategy_rotation_20261013/library.parquet")
    lib.index = pd.DatetimeIndex(lib.index)
    lib.index = lib.index.tz_localize("UTC") if lib.index.tz is None else lib.index.tz_convert("UTC")
    A = cb.daily_book(frames, cb.crowd_ma200)
    legs = pd.DataFrame(dict(A=A, B=cb.daily_book(frames, cb.top_follow), C=lib["ARCH_TREND_LONG"])).fillna(0.0)
    legs = legs[(legs.index >= PERIODS["selection"][0]) & (legs.index < PERIODS["test_11m"][1])]
    basket = legs.mean(axis=1)
    res["basket_EW_ABC"] = all_metrics(basket)
    res["A_CROWD_MA200_repro"] = all_metrics(legs["A"])
    print("basket", res["basket_EW_ABC"], "A", res["A_CROWD_MA200_repro"], flush=True)
    sel_mask = legs.index < PERIODS["selection"][1]

    def leg_eval(trades, name):
        st, d = event_stats(trades, coins)
        bk = book(trades, coins, grid).reindex(legs.index).fillna(0.0)
        x = pd.concat([legs, bk.rename("X")], axis=1)
        corr_sel = float(bk[sel_mask].corr(basket[sel_mask]))
        corr_test = float(bk[~sel_mask].corr(basket[~sel_mask]))
        b4 = x.mean(axis=1)
        r = dict(event_stats=st, book=all_metrics(bk), corr_with_basket=dict(selection=round(corr_sel, 3), test_11m=round(corr_test, 3)),
                 corr_with_A_selection=round(float(bk[sel_mask].corr(legs["A"][sel_mask])), 3),
                 basket_plus_leg=all_metrics(b4))
        sel = st.get("selection", {})
        r["admission"] = dict(
            standalone=bool((r["book"]["selection"]["sharpe"] or 0) >= 0.5 or (sel.get("n", 0) >= 30 and sel.get("mean_net_bps", -1) > 0 and (sel.get("t_clustered") or 0) >= 2)),
            low_corr=bool(abs(corr_sel) < 0.3) if np.isfinite(corr_sel) else False,
            raises_basket=bool((r["basket_plus_leg"]["selection"]["sharpe"] or 0) > (res["basket_EW_ABC"]["selection"]["sharpe"] or 0)))
        r["admission"]["admitted"] = all(r["admission"].values())
        print(name, json.dumps({k: v for k, v in r.items()}, default=str), flush=True)
        return r, d

    picks = {}
    # H1
    tr = signals(coins, ev, rule_h1, thr=1.0, H=48)
    picks["H1_pre_event_crowd_fade_z24_1.0_H48"], d1 = leg_eval(tr, "H1")
    # mechanism control: same rule on non-event days at hours 12 and 17 UTC
    ctl_rows = []
    days = pd.date_range(PERIODS["selection"][0], PERIODS["test_11m"][1], freq="D", tz="UTC")
    for D in days:
        if D.date() in near:
            continue
        for h in (12, 17):
            t = D + pd.Timedelta(hours=h)
            for s, co in coins.items():
                side, t0, H = rule_h1(co, t, thr=1.0, H=48)
                if side:
                    ctl_rows.append(dict(event_date=str(D.date()), kind="CTRL", coin=s, t=t0, side=side, H=H))
    cst, _ = event_stats(ctl_rows, coins)
    picks["H1_pre_event_crowd_fade_z24_1.0_H48"]["non_event_control"] = {k: {kk: vv for kk, vv in v.items() if kk != "by_kind"} for k, v in cst.items()}
    print("H1 control", picks["H1_pre_event_crowd_fade_z24_1.0_H48"]["non_event_control"], flush=True)
    # H2
    tr = signals(coins, ev, rule_h2, k=2, H=48)
    picks["H2_post_event_drift_k2_H48"], _ = leg_eval(tr, "H2")
    # H3
    tr = signals(coins, ev, rule_h3, k=2, H=24, thr=1.5)
    picks["H3_post_event_reversal_k2_thr1.5_H24"], _ = leg_eval(tr, "H3")

    # H4: CROWD_MA200 flat (or half) on event days
    ev_dates = pd.DatetimeIndex(pd.to_datetime(ev["event_date"]).dt.tz_localize("UTC"))
    h4 = {}
    for name, mult in (("H4_flat_on_event_days", 0.0), ("H4_half_on_event_days_sensitivity", 0.5)):
        def wfn(f, mult=mult):
            w = cb.crowd_ma200(f)
            on_ev = f.index.floor("D").isin(ev_dates)
            return np.where(on_ev, w * mult, w)
        d4 = cb.daily_book(frames, wfn).reindex(legs.index).fillna(0.0)
        m = all_metrics(d4)
        sel = m["selection"]
        h4[name] = dict(book=m, beats_reference=bool(sel["sharpe"] > 1.42 and sel["max_dd_pct"] > -25.3),
                        beats_repro=bool(sel["sharpe"] > res["A_CROWD_MA200_repro"]["selection"]["sharpe"] and sel["max_dd_pct"] > res["A_CROWD_MA200_repro"]["selection"]["max_dd_pct"]))
        print(name, h4[name], flush=True)
    # A's PnL on event days vs other days (descriptive)
    on = legs.index.isin(ev_dates)
    h4["A_daily_pnl_event_vs_other_selection_bps"] = dict(
        event_days=round(float(legs["A"][on & sel_mask].mean() * 1e4), 2), other_days=round(float(legs["A"][~on & sel_mask].mean() * 1e4), 2),
        event_sd=round(float(legs["A"][on & sel_mask].std() * 1e4), 1), other_sd=round(float(legs["A"][~on & sel_mask].std() * 1e4), 1),
        n_event_days=int((on & sel_mask).sum()))
    picks["H4"] = h4
    print("H4 A event vs other", h4["A_daily_pnl_event_vs_other_selection_bps"], flush=True)
    res["picks"] = picks

    # Sensitivity grids (event-level only; not used for choice)
    sens = {}
    for thr in (0.5, 1.0, 1.5):
        for H in (24, 48, 72):
            st, _ = event_stats(signals(coins, ev, rule_h1, thr=thr, H=H), coins)
            sens[f"H1_z24_thr{thr}_H{H}"] = {p: {k: v for k, v in st.get(p, {}).items() if k != "by_kind"} for p in ("selection", "test_11m")}
    for H in (24, 48, 72):
        st, _ = event_stats(signals(coins, ev, rule_h1, thr=1.5, H=H, sig="funding"), coins)
        sens[f"H1_funding_z_thr1.5_H{H}"] = {p: {k: v for k, v in st.get(p, {}).items() if k != "by_kind"} for p in ("selection", "test_11m")}
    for k in (1, 2, 4):
        for H in (24, 48, 72):
            st, _ = event_stats(signals(coins, ev, rule_h2, k=k, H=H), coins)
            sens[f"H2_k{k}_H{H}"] = {p: {kk: v for kk, v in st.get(p, {}).items() if kk != "by_kind"} for p in ("selection", "test_11m")}
    for thr in (0.0, 1.0, 1.5, 2.0):
        for H in (12, 24, 48):
            st, _ = event_stats(signals(coins, ev, rule_h3, k=2, H=H, thr=thr), coins)
            sens[f"H3_thr{thr}_H{H}"] = {p: {k: v for k, v in st.get(p, {}).items() if k != "by_kind"} for p in ("selection", "test_11m")}
    res["sensitivity"] = sens
    for k, v in sens.items():
        print(k, {p: (x.get("n"), x.get("mean_net_bps"), x.get("t_clustered")) for p, x in v.items()}, flush=True)
    (out / "agent_macro_report.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
