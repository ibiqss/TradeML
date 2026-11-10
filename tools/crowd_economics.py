"""CROWD economics levers: L1 maker cost, L2 turnover (hysteresis / min hold), L3 inverse-vol weights, L4 causal trait-based universe.

Plan: analysis/strategy_factory/ideas/crowd_economics_20261015/PLAN.md (commit 4c040ff7), written before results.
Previously inspected history; descriptive / discovery only (L4 partly data-inspired).
Usage: python tools/crowd_economics.py OUT_DIR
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
import crowd_multicoin as cm  # noqa: E402  (imports crowd_variants -> refresh_20261014 paths)
import crowd_variants as cv  # noqa: E402
import combo_context_study as cc  # noqa: E402

REF = cm.REF
ALTS = ("AVAX", "LTC", "DOT", "NEAR", "BCH", "TRX", "ATOM", "ETC", "XRP", "BNB", "DOGE", "ADA", "LINK")
CGROUP = ("SUI", "1000PEPE", "ARB", "OP", "APT")
XSNAP_C = ROOT / "data/snapshots/xcoinsC_20261015"
XBYBIT_C = ROOT / "data/snapshots/crowd_xex_bybitC_20261015"
SEL, TEST, L3W = cv.SEL, cv.TEST, cv.L3
TAKER, MAKER, FALLBACK, MIXED = 0.001, 0.0002, 0.0006, 0.0006
THROUGH = 1e-4


# ---------------------------------------------------------------- data
def load_frames():
    frames, grid = cc.build()
    for s in REF:
        frames[s]["bybit_z"] = cc.z(cv.xex.ratio_series(cv.BYBIT, "bybit", s, grid)[0])
    for s in ALTS:
        frames[s] = cm.new_frame(s, grid)
    snaps, byb = cm.XSNAP, cm.XBYBIT
    cm.XSNAP, cm.XBYBIT = XSNAP_C, XBYBIT_C
    try:
        for s in CGROUP:
            frames[s] = cm.new_frame(s, grid)
    finally:
        cm.XSNAP, cm.XBYBIT = snaps, byb
    return frames, grid


def raw_traits_daily(s):
    """Daily quote volume, daily median OI value and hourly log ratio (for causal trailing traits)."""
    import crowd_coin_traits as ct
    ct.SNAPS = (cm.XSNAP, cm.XSNAP_OLD, XSNAP_C)
    kp, mp = ct.paths(s)
    k = pd.read_parquet(kp, columns=["timestamp", "quote_volume"])
    t = cc._utc(k["timestamp"])
    vol = pd.Series(k["quote_volume"].astype(float).to_numpy(), index=t).groupby(t.dt.floor("D").to_numpy()).sum()
    m = pd.read_parquet(mp, columns=["create_time", "sum_open_interest_value", "count_long_short_ratio"])
    m.index = cc._utc(m["create_time"])
    m = m.sort_index()
    oi = m["sum_open_interest_value"].astype(float).resample("1D").median()
    lsh = np.log(m["count_long_short_ratio"].astype(float).dropna().resample("1h").last().dropna())
    vol.index = pd.DatetimeIndex(vol.index).tz_localize("UTC") if pd.DatetimeIndex(vol.index).tz is None else vol.index
    return vol, oi, lsh


# ---------------------------------------------------------------- signals (daily, at 00:00 UTC)
def daily_side(z, mode):
    """Contrarian side per day from z24 at 00:00. mode: None | 'hyst' | 'hold3'."""
    out = np.zeros(len(z))
    cur, left = 0.0, 0
    for i, v in enumerate(z):
        raw = 0.0 if not np.isfinite(v) else (-1.0 if v > .5 else (1.0 if v < -.5 else 0.0))
        if mode is None:
            cur = raw
        elif mode == "hyst":
            if raw != 0:
                cur = raw
            elif cur != 0 and np.isfinite(v) and (-np.sign(v) == cur) and abs(v) > .25:
                pass
            else:
                cur = 0.0
        elif mode == "hold3":
            if raw != 0:
                cur, left = raw, 2
            elif cur != 0 and left > 0:
                left -= 1
            else:
                cur, left = 0.0, 0
        out[i] = cur
    return out


def weights(f, mode, use_btc):
    """Daily target weight (units: full size) at 00:00 rows, CROWD_MA200 sizing on the coin's (or BTC's) own SMA regime."""
    at = f.index.hour == 0
    zcol = "btc_z" if use_btc else "global_ls_z"
    z24 = f[zcol].rolling(24, min_periods=12).mean()[at].to_numpy()
    side = daily_side(z24, mode)
    if use_btc:  # BTCSIG_BTCREG: BTC's regime
        reg = f["btc_regime"][at].to_numpy()
    else:
        reg = cv.regime(f)[at]
    size = np.where(side == 0, 0.0, np.where(side * np.nan_to_num(reg) > 0, 1.0, 0.5))
    return pd.Series(side * size, index=f.index[at])


# ---------------------------------------------------------------- book
def coin_book(f, w_daily, coef_daily, cost_mode, win=None, *, components=False):
    """Return daily net, exposure and turnover; optionally include hourly components.

    The fourth result, when requested, is indexed by hour-close time in UTC.
    Its signed funding PnL and cost columns satisfy, within floating-point
    tolerance, net = gross_price_pnl + funding_pnl - fee - slippage. Signed
    slippage can be negative. Costs are attributed one hour after the daily
    position decision, as in the returned daily net. Held weight is the book's
    full exposure; episode eligibility masks may exclude some of it.
    """
    pos_d = (w_daily * coef_daily.reindex(w_daily.index).fillna(0.0)).fillna(0.0)
    pos = pos_d.reindex(f.index).ffill().fillna(0.0)
    held = pos.shift(1).fillna(0.0)
    price_pnl = held * f["close"].pct_change(fill_method=None).fillna(0.0)
    funding_cost = held * f["fund_hourly"]
    r = price_pnl - funding_cost
    dlt = pos_d.diff().fillna(pos_d)
    if cost_mode == "taker":
        c = dlt.abs() * TAKER
    elif cost_mode == "mixed":
        c = dlt.abs() * MIXED
    else:
        P = f["close"].reindex(dlt.index).to_numpy()
        ent = win.reindex(dlt.index)
        d = dlt.to_numpy()
        filled = np.where(d > 0, ent["fmin"].to_numpy() < P * (1 - THROUGH), ent["fmax"].to_numpy() > P * (1 + THROUGH))
        slip = np.where(np.isfinite(ent["c60"].to_numpy()), d * (ent["c60"].to_numpy() / P - 1), 0.0)
        c = pd.Series(np.where(d == 0, 0.0, np.where(filled, np.abs(d) * MAKER, np.abs(d) * FALLBACK + slip)), index=dlt.index)
    cost = c.copy()
    cost.index = cost.index + pd.Timedelta(hours=1)  # paid when the held position changes
    r = r - cost.reindex(f.index).fillna(0.0)
    g = held.abs()
    result = (r.groupby(r.index.floor("D")).sum(), g.groupby(g.index.floor("D")).mean(), dlt.abs())
    if not components:
        return result

    if cost_mode in ("taker", "mixed"):
        fee = c
        slippage = pd.Series(0.0, index=dlt.index)
    else:
        fee = pd.Series(np.where(d == 0, 0.0, np.where(filled, np.abs(d) * MAKER, np.abs(d) * FALLBACK)), index=dlt.index)
        slippage = pd.Series(np.where((d != 0) & ~filled, slip, 0.0), index=dlt.index)
    fee = fee.copy()
    slippage = slippage.copy()
    fee.index = fee.index + pd.Timedelta(hours=1)
    slippage.index = slippage.index + pd.Timedelta(hours=1)
    hourly = pd.DataFrame({
        "held_weight": held,
        "gross_price_pnl": price_pnl,
        "funding_pnl": -funding_cost,
        "fee": fee.reindex(f.index).fillna(0.0),
        "slippage": slippage.reindex(f.index).fillna(0.0),
    })
    hourly.index = pd.to_datetime(hourly.index, utc=True)
    return (*result, hourly)


def daily_vol(f):
    c = f["close"][f.index.hour == 0]
    return c.pct_change(fill_method=None).rolling(60, min_periods=30).std()


def portfolio(frames, members, mode, cost_mode, invvol, wins):
    """members: DataFrame (daily index, coin columns) with values 0 (out) / 'own' / 'btc'."""
    days = members.index
    active = members.ne(0)
    if invvol:
        inv = pd.DataFrame({s: 1 / daily_vol(frames[s]).reindex(days) for s in members.columns})
        inv = inv.where(active)
        coef = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)
    else:
        coef = active.astype(float).div(active.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    nets, grosses, turns = [], [], []
    for s in members.columns:
        f = frames[s]
        w_own = weights(f, mode, False)
        w_btc = weights(f, mode, True) if s not in REF else w_own
        w = pd.Series(np.where(members[s].reindex(w_own.index) == "btc", w_btc, np.where(members[s].reindex(w_own.index) == "own", w_own, 0.0)), index=w_own.index)
        cm_ = cost_mode if not (cost_mode == "maker" and s not in REF) else "mixed"
        n, g, t = coin_book(f, w, coef[s], cm_, wins.get(s))
        nets.append(n)
        grosses.append(g)
        turns.append(t)
    net = pd.concat(nets, axis=1).fillna(0.0).sum(axis=1)
    gross = pd.concat(grosses, axis=1).fillna(0.0).sum(axis=1)
    turn = pd.concat(turns, axis=1).fillna(0.0).sum(axis=1)
    return pd.DataFrame(dict(net=net, gross=gross)), turn


def l4_members(frames, days):
    """Monthly causal membership from trailing-365d traits; REF always 'own'."""
    tr = {}
    for s in frames:
        tr[s] = raw_traits_daily(s)
    month_starts = pd.date_range(days.min().normalize(), days.max(), freq="MS", tz="UTC")
    rows = {}
    log = {}
    for m0 in month_starts:
        lo = m0 - pd.Timedelta(days=365)
        info = {}
        for s, (vol, oi, lsh) in tr.items():
            h = lsh[(lsh.index >= lo) & (lsh.index < m0)]
            if len(h) < 300 * 24 or lsh.index.min() > lo:
                continue
            v = vol[(vol.index >= lo) & (vol.index < m0)]
            o = oi[(oi.index >= lo) & (oi.index < m0)]
            info[s] = dict(crowd_move=float(h.diff(24).std()), oi_to_volume=float((o / v.reindex(o.index)).median()))
        if not info:
            continue
        mv = np.median([x["crowd_move"] for x in info.values()])
        ov = np.median([x["oi_to_volume"] for x in info.values()])
        row = {}
        for s in frames:
            if s in REF:
                row[s] = "own"
            elif s in info and info[s]["crowd_move"] >= mv:
                row[s] = "own"
            elif s in info and info[s]["oi_to_volume"] <= ov:
                row[s] = "btc"
            else:
                row[s] = 0
        rows[m0] = row
        log[str(m0.date())] = {s: v for s, v in row.items() if v}
    mem = pd.DataFrame(rows).T.reindex(days, method="ffill").fillna(0)
    for s in REF:
        mem[s] = "own"
    return mem, log


def metrics(d, lo, hi, turn=None):
    m = cm.metrics(d, lo, hi)
    x = d[(d.index >= lo) & (d.index < hi)]
    if turn is not None and len(x):
        t = turn[(turn.index >= lo) & (turn.index < hi)]
        m["turnover_per_year"] = round(float(t.sum() / (len(x) / 365)), 1)
    return m


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, grid = load_frames()
    btc_reg = pd.Series(cv.regime(frames["BTC"]), index=grid)
    for s, f in frames.items():
        f["btc_z"] = frames["BTC"]["global_ls_z"]
        f["btc_regime"] = btc_reg
    import maker_execution as mx
    wins = {s: mx.windows(s) for s in REF}
    days = pd.DatetimeIndex(sorted(set(frames["BTC"].index[frames["BTC"].index.hour == 0])))
    p3_mem = pd.DataFrame("own", index=days, columns=list(REF))
    l4_mem, l4_log = l4_members(frames, days)
    res = dict(schema_version="crowd_economics_v1", plan_commit="4c040ff7", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", configs={},
               l4_membership_monthly=l4_log)
    configs = []
    for cost in ("taker", "maker"):
        for mode in (None, "hyst", "hold3"):
            for inv in (False, True):
                configs.append(("P3", p3_mem, cost, mode, inv))
            configs.append(("L4", l4_mem, cost, mode, True))
    base_vol = None
    for uni, mem, cost, mode, inv in configs:
        key = f"{uni}|{cost}|{mode or 'none'}|{'invvol' if inv else 'ew'}"
        d, turn = portfolio(frames, mem, mode, cost, inv, wins)
        sel = d[(d.index >= SEL[0]) & (d.index < SEL[1])]["net"]
        if base_vol is None:
            base_vol = sel.std()
        scale = float(base_vol / sel.std())
        dm = d.copy()
        dm["net"], dm["gross"] = d["net"] * scale, d["gross"] * scale
        s20 = float(0.20 / (sel.std() * math.sqrt(365)))
        d20 = d.copy()
        d20["net"], d20["gross"] = d["net"] * s20, d["gross"] * s20
        r = {p: metrics(dm, *w, turn) for p, w in (("selection", SEL), ("test", TEST), ("last3m", L3W))}
        v20 = {p: metrics(d20, *w) for p, w in (("selection", SEL), ("test", TEST))}
        res["configs"][key] = dict(risk_scale=round(scale, 3), risk_matched=r, at_20pct_vol=dict(scale=round(s20, 3),
                                   selection_cagr_pct=v20["selection"].get("cagr_pct"), test_total_pct=v20["test"].get("total_pct"),
                                   test_max_dd_pct=v20["test"].get("max_dd_pct")))
        print(f"{key:28s} scale {scale:4.2f} | SEL cagr {r['selection']['cagr_pct']:5.1f} sh {r['selection']['sharpe']:4.2f} dd {r['selection']['max_dd_pct']:6.1f} "
              f"cal {r['selection']['calmar']} turn {r['selection'].get('turnover_per_year')} | TEST {r['test']['total_pct']:6.1f} sh {r['test']['sharpe']:4.2f} "
              f"dd {r['test']['max_dd_pct']:6.1f} -b5 {r['test']['without_best5_pct']} | L3 {r['last3m']['total_pct']} | @20%vol SEL cagr {v20['selection'].get('cagr_pct')} "
              f"TEST {v20['test'].get('total_pct')}", flush=True)
    b = res["configs"]["P3|taker|none|ew"]["risk_matched"]
    verdict = {}
    for k, v in res["configs"].items():
        r = v["risk_matched"]
        verdict[k] = bool((r["selection"]["calmar"] or -9) > (b["selection"]["calmar"] or 9) and r["selection"]["sharpe"] > b["selection"]["sharpe"]
                          and r["test"]["sharpe"] >= b["test"]["sharpe"] - 0.1)
    res["works_vs_P3_base"] = verdict
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_economics.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("works:", [k for k, v in verdict.items() if v])


if __name__ == "__main__":
    main()
