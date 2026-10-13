"""Sideways carry / funding / basis legs (pre-registered part).

Plan: analysis/strategy_factory/ideas/agent_side_carry_20261013/PLAN.md (written before any outcome). Exploration only.

Usage: python tools/agent_side_carry_study.py OUT_DIR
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
import combo_context_study as cc  # noqa: E402
import crowd_basket as cb  # noqa: E402

SEL0, SPLIT, END, L3 = (pd.Timestamp(x, tz="UTC") for x in ("2022-03-01", "2025-11-01", "2026-10-11", "2026-07-11"))
PERIODS = dict(selection=(SEL0, SPLIT), test=(SPLIT, END), last3m=(L3, END))
COST = 0.001
BORROW = 0.10 / 8760
SYMS = cc.SYMBOLS
CACHE_COLS = ["close", "fund_hourly", "funding_7d", "funding_z", "premium_z", "basis_z", "global_ls_z", "toptrader_z"]


# ---------------- data ----------------

def load(cache: Path):
    if cache.exists():
        allf = pd.read_parquet(cache)
        frames = {s: allf[[c for c in allf.columns if c.startswith(s + "|")]].rename(columns=lambda c: c.split("|", 1)[1]) for s in SYMS}
        return frames
    frames, grid = cc.build()
    out = {}
    for s in SYMS:
        f = frames[s][CACHE_COLS].copy()
        f["spot"] = cc.known(cc.read(cc.SNAP / f"spot_historical/{s}USDT_1h.parquet", ["close"], shift=cc.HOUR)["close"], grid)
        by = pd.read_parquet(cc.NEW / f"bybit/{s}USDT_funding.parquet")
        t = cc._utc(by["timestamp"]).dt.ceil("h")
        rate = pd.Series(by["funding_rate"].astype(float).to_numpy(), index=t).groupby(level=0).sum()
        f["bybit_fund_hourly"] = rate.reindex(grid).fillna(0.0)
        seen = pd.Series(rate.index, index=rate.index).reindex(rate.index.union(grid)).ffill().reindex(grid)
        f["bybit_ok"] = ((pd.Series(grid, index=grid) - seen) <= pd.Timedelta(hours=9)).astype(float)
        out[s] = f
    allf = pd.concat({s: out[s] for s in SYMS}, axis=1)
    allf.columns = [f"{a}|{b}" for a, b in allf.columns]
    cache.parent.mkdir(parents=True, exist_ok=True)
    allf.to_parquet(cache)
    return out


def daily(f):
    return f[f.index.hour == 0]


def er14(f):
    c = daily(f)["close"]
    return (c - c.shift(14)).abs() / c.diff().abs().rolling(14).sum()


def sideways(f):
    e = er14(f)
    return (e < 0.25) & e.notna()


# ---------------- simulation ----------------

def sim(f, perp_w, spot_w=None, fund_extra=None, cost_legs=1):
    """perp_w/spot_w: daily (hour-0) position as multiple of the coin's notional slot (1/3 of book). Returns hourly pnl, held."""
    idx = f.index

    def hold(w):
        pos = w.reindex(idx).where(idx.hour == 0).ffill().fillna(0.0) / 3
        return pos.shift(1).fillna(0.0)

    hp = hold(perp_w)
    r = f["close"].pct_change().fillna(0.0)
    pnl = hp * r - hp * f["fund_hourly"] - hp.diff().abs().fillna(0.0) * COST * cost_legs
    if spot_w is not None:
        hs = hold(spot_w)
        rs = f["spot"].pct_change().fillna(0.0)
        pnl = pnl + hs * rs - hs.diff().abs().fillna(0.0) * COST - (-hs).clip(lower=0) * BORROW
    if fund_extra is not None:  # cross-venue: held = +1 means short Bybit / long Binance (price legs assumed to offset)
        pnl = hp * fund_extra - hp.diff().abs().fillna(0.0) * COST * cost_legs  # overrides price/funding of a single perp
    return pnl, hp


def entries(w):
    w = w.fillna(0.0)
    prev = w.shift(1).fillna(0.0)
    return int(((w != 0) & (np.sign(w) != np.sign(prev))).sum())


# ---------------- families ----------------

def f1_carry(f, side_state, theta, gate, two_sided):
    d = daily(f)
    f7a = d["funding_7d"] * 365 / 7
    g = side_state.reindex(d.index).fillna(False) if gate == "SIDEWAYS" else pd.Series(True, index=d.index)
    st, out = 0.0, []
    for v, ok in zip(f7a.to_numpy(), g.to_numpy()):
        if not np.isfinite(v) or not ok:
            st = 0.0
        elif st == 1.0 and v < 0:
            st = 0.0
        elif st == -1.0 and v > 0:
            st = 0.0
        if st == 0.0 and np.isfinite(v) and ok:
            if v >= theta:
                st = 1.0
            elif two_sided and v <= -theta:
                st = -1.0
        out.append(st)
    s = pd.Series(out, index=d.index)
    return dict(perp=-s, spot=s, state=s)


def f23_mr(f, side_state, col, k, H):
    d = daily(f)
    x = d[col]
    sw = side_state.reindex(d.index).fillna(False)
    trig = pd.Series(np.where((x >= k) & sw, -1.0, np.where((x <= -k) & sw, 1.0, np.nan)), index=d.index)
    pos = trig.ffill(limit=H - 1).fillna(0.0) if H > 1 else trig.fillna(0.0)
    return dict(perp=pos, spot=None, state=pos)


def f4_basis(f, side_state, k):
    d = daily(f)
    bz = d["basis_z"].to_numpy()
    sw = side_state.reindex(d.index).fillna(False).to_numpy()
    st, age, out = 0.0, 0, []
    for v, ok in zip(bz, sw):
        if st != 0.0:
            age += 1
            if not np.isfinite(v) or age >= 7 or (st == -1.0 and v <= 0) or (st == 1.0 and v >= 0):
                st, age = 0.0, 0
        if st == 0.0 and ok and np.isfinite(v):
            if v >= k:
                st, age = -1.0, 0
            elif v <= -k:
                st, age = 1.0, 0
        out.append(st)
    s = pd.Series(out, index=d.index)
    return dict(perp=s, spot=-s, state=s)


def f5_xex(f, side_state, theta, gate):
    diff_h = (f["bybit_fund_hourly"] - f["fund_hourly"]).where(f["bybit_ok"] > 0, 0.0)
    ok_h = f["bybit_ok"].rolling(168).min()
    d7 = diff_h.rolling(168).sum() / 7 * 365
    d = daily(f)
    v7 = d7.reindex(d.index).where(ok_h.reindex(d.index) > 0)
    g = side_state.reindex(d.index).fillna(False) if gate == "SIDEWAYS" else pd.Series(True, index=d.index)
    st, out = 0.0, []
    for v, ok in zip(v7.to_numpy(), g.to_numpy()):
        if not np.isfinite(v) or not ok or (st == 1.0 and v < 0) or (st == -1.0 and v > 0):
            st = 0.0
        if st == 0.0 and np.isfinite(v) and ok and abs(v) >= theta:
            st = float(np.sign(v))
        out.append(st)
    s = pd.Series(out, index=d.index)
    return dict(perp=s, spot=None, state=s, fund_extra=diff_h)


def configs():
    out = []
    for side in ("LONG_CARRY", "TWO_SIDED"):
        for gate in ("NONE", "SIDEWAYS"):
            for th in (0.05, 0.10, 0.20):
                out.append(dict(family="F1_CARRY", name=f"CARRY_{side}_{gate}_t{int(th*100)}", axis=th, group=(side, gate), cap=1.5,
                                fn=lambda f, sw, th=th, gate=gate, side=side: f1_carry(f, sw, th, gate, side == "TWO_SIDED")))
    for fam, col in (("F2_FUND_MR", "funding_z"), ("F3_PREM_MR", "premium_z")):
        for H in (1, 3):
            for k in (1.0, 1.5, 2.0):
                out.append(dict(family=fam, name=f"{fam[3:]}_k{k}_H{H}", axis=k, group=(H,), cap=1.0,
                                fn=lambda f, sw, col=col, k=k, H=H: f23_mr(f, sw, col, k, H)))
    for k in (1.5, 2.0, 2.5):
        out.append(dict(family="F4_BASIS_DN", name=f"BASIS_DN_k{k}", axis=k, group=(), cap=1.5, fn=lambda f, sw, k=k: f4_basis(f, sw, k)))
    for gate in ("NONE", "SIDEWAYS"):
        for th in (0.05, 0.10):
            out.append(dict(family="F5_XEX_FUND", name=f"XEX_{gate}_t{int(th*100)}", axis=th, group=(gate,), cap=1.0,
                            fn=lambda f, sw, th=th, gate=gate: f5_xex(f, sw, th, gate)))
    return out


# ---------------- evaluation ----------------

def to_day(h):
    return h.groupby(h.index.floor("D")).sum()


def run_config(cfg, frames, sws):
    coin_daily, coin_side, trades, expo = {}, {}, {}, []
    for s in SYMS:
        f = frames[s]
        sig = cfg["fn"](f, sws[s])
        if "fund_extra" in sig:
            pnl, held = sim(f, sig["perp"], fund_extra=sig["fund_extra"], cost_legs=2)
        else:
            pnl, held = sim(f, sig["perp"], sig["spot"])
        coin_daily[s] = to_day(pnl) / cfg["cap"]
        coin_side[s] = sws[s].reindex(coin_daily[s].index).fillna(False)
        st = sig["state"]
        trades[s] = st
        expo.append(to_day(held.abs()) / 24 * 3)
    total = pd.concat(coin_daily, axis=1).sum(axis=1)
    return dict(daily=total, coin_daily=coin_daily, coin_side=coin_side, state=trades, expo=pd.concat(expo, axis=1).mean(axis=1))


def cutp(x, lo, hi):
    return x[(x.index >= lo) & (x.index < hi)]


def leg_report(r, lo, hi, notional_cap=None):
    m = cb.metrics(r["daily"], lo, hi)
    m.pop("by_year", None)
    sw = sum(float(cutp(r["coin_daily"][s][r["coin_side"][s]], lo, hi).sum()) for s in SYMS)
    nsw = sum(float(cutp(r["coin_daily"][s][~r["coin_side"][s]], lo, hi).sum()) for s in SYMS)
    m["sideways_pnl_pct"], m["non_sideways_pnl_pct"] = round(sw * 100, 2), round(nsw * 100, 2)
    m["trades"] = sum(entries(cutp(r["state"][s], lo, hi)) for s in SYMS)
    m["exposure"] = round(float(cutp(r["expo"], lo, hi).mean()), 3)
    x = cutp(r["daily"], lo, hi)
    m["annual_pct"] = round(float(x.mean() * 365 * 100), 2)
    return m


def sharpe(x):
    return float(x.mean() / x.std() * math.sqrt(365)) if x.std() > 0 else 0.0


def basket_report(d, mkt_sw, lo, hi):
    m = cb.metrics(d, lo, hi)
    x = cutp(d, lo, hi)
    sw = mkt_sw.reindex(x.index).fillna(False)
    m["sideways_days_pnl_pct"], m["non_sideways_days_pnl_pct"] = round(float(x[sw].sum() * 100), 2), round(float(x[~sw].sum() * 100), 2)
    m["sideways_days"], m["days"] = int(sw.sum()), int(len(x))
    return m


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    cache = Path(sys.argv[2]) if len(sys.argv) > 2 else out / "_cache_frames.parquet"
    frames = load(cache)
    sws = {s: sideways(frames[s]) for s in SYMS}
    # ---- basket A+B+C (A, B from crowd_basket daily_book; needs full cc frames columns used there) ----
    legs = pd.DataFrame(dict(A=cb.daily_book(frames, cb.crowd_ma200), B=cb.daily_book(frames, cb.top_follow)))
    lib = pd.read_parquet(ROOT / "analysis/strategy_factory/ideas/strategy_rotation_20261013/library.parquet")
    lib.index = pd.DatetimeIndex(lib.index)
    lib.index = lib.index.tz_localize("UTC") if lib.index.tz is None else lib.index.tz_convert("UTC")
    legs["C"] = lib["ARCH_TREND_LONG"]
    legs = legs.fillna(0.0)
    legs = legs[(legs.index >= SEL0) & (legs.index < END)]
    base = legs[["A", "B", "C"]].mean(axis=1)
    sw_count = pd.concat({s: sws[s] for s in SYMS}, axis=1).fillna(False).sum(axis=1)
    mkt_sw = sw_count >= 2
    sel_base_sh = sharpe(cutp(base, SEL0, SPLIT))

    results, series = {}, {}
    for cfg in configs():
        r = run_config(cfg, frames, sws)
        d = r["daily"].reindex(legs.index).fillna(0.0)
        r["daily"] = d
        series[cfg["name"]] = d
        sel = cutp(d, SEL0, SPLIT)
        b3 = cutp(legs[["A", "B", "C"]], SEL0, SPLIT)
        ew4 = (b3.sum(axis=1) + sel) / 4
        vol = np.append(b3.std().to_numpy(), sel.std())
        iv = (1 / vol) / (1 / vol).sum() if np.all(vol > 0) else np.ones(4) / 4
        vol3 = b3.std().to_numpy()
        iv3 = (1 / vol3) / (1 / vol3).sum()
        iv4_sh = sharpe(pd.concat([b3, sel.rename("L")], axis=1) @ iv)
        iv3_sh = sharpe(b3 @ iv3)
        res = {p: leg_report(r, lo, hi) for p, (lo, hi) in PERIODS.items()}
        res["corr_basket"] = {p: round(float(cutp(d, lo, hi).corr(cutp(base, lo, hi))), 3) for p, (lo, hi) in PERIODS.items()}
        res["sel_sharpe_ew4"], res["sel_sharpe_ew3"] = round(sharpe(ew4), 3), round(sel_base_sh, 3)
        res["sel_sharpe_iv4"], res["sel_sharpe_iv3"] = round(iv4_sh, 3), round(iv3_sh, 3)
        res["family"], res["axis"], res["group"], res["capital_factor"] = cfg["family"], cfg["axis"], list(cfg["group"]), cfg["cap"]
        res["selection_sharpe"] = round(sharpe(sel), 3)
        results[cfg["name"]] = res
        print(cfg["name"], "sel", (res["selection"]["total_pct"], res["selection"]["sharpe"], res["selection"]["sideways_pnl_pct"]),
              "corr", res["corr_basket"]["selection"], "ew4", res["sel_sharpe_ew4"], "trades", res["selection"]["trades"], flush=True)

    # ---- plateau selection per family ----
    winners = {}
    for fam in sorted({v["family"] for v in results.values()}):
        names = [n for n, v in results.items() if v["family"] == fam]
        scores = {}
        for n in names:
            v = results[n]
            sib = sorted([m for m in names if results[m]["group"] == v["group"]], key=lambda m: results[m]["axis"])
            i = sib.index(n)
            nb = sib[max(0, i - 1): i + 2]
            scores[n] = float(np.mean([results[m]["selection_sharpe"] for m in nb]))
            results[n]["plateau_score"] = round(scores[n], 3)
        best = max(names, key=lambda n: (scores[n], -results[n]["selection"]["trades"]))
        v = results[best]
        checks = dict(sel_total_pos=v["selection"]["total_pct"] > 0, sel_sideways_pos=v["selection"]["sideways_pnl_pct"] > 0,
                      corr_lt_03=v["corr_basket"]["selection"] < 0.3, ew_sharpe_up=v["sel_sharpe_ew4"] > v["sel_sharpe_ew3"])
        winners[fam] = dict(winner=best, checks=checks, admitted=all(checks.values()),
                            equal_risk_agrees=(v["sel_sharpe_iv4"] > v["sel_sharpe_iv3"]) == checks["ew_sharpe_up"])
    admitted = [w["winner"] for w in winners.values() if w["admitted"]]
    dn = [n for n in admitted if results[n]["family"] in ("F1_CARRY", "F5_XEX_FUND")]
    if len(dn) > 1:
        keep = max(dn, key=lambda n: results[n]["sel_sharpe_ew4"])
        admitted = [n for n in admitted if n not in dn or n == keep]
    baskets = {"EW(A+B+C)": base}
    for n in admitted:
        baskets[f"EW(A+B+C+{n})"] = pd.concat([legs[["A", "B", "C"]], series[n].rename(n)], axis=1).mean(axis=1)
    if len(admitted) > 1:
        baskets["EW(A+B+C+all_admitted)"] = pd.concat([legs[["A", "B", "C"]]] + [series[n].rename(n) for n in admitted], axis=1).mean(axis=1)
    # scale all to base selection vol for a like-for-like view
    base_vol = cutp(base, SEL0, SPLIT).std()
    for k in list(baskets):
        if k != "EW(A+B+C)":
            baskets[k + "_scaled_to_base_vol"] = baskets[k] * base_vol / cutp(baskets[k], SEL0, SPLIT).std()
    bres = {k: {p: basket_report(v, mkt_sw, lo, hi) for p, (lo, hi) in PERIODS.items()} for k, v in baskets.items()}
    legs_rep = {k: {p: basket_report(legs[k], mkt_sw, lo, hi) for p, (lo, hi) in PERIODS.items()} for k in ("A", "B", "C")}
    res = dict(schema_version="agent_side_carry_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
               plan="analysis/strategy_factory/ideas/agent_side_carry_20261013/PLAN.md",
               sideways_share={s: round(float(cutp(sws[s].astype(float), SEL0, END).mean()), 3) for s in SYMS},
               market_sideways_share={p: round(float(cutp(mkt_sw.astype(float), lo, hi).mean()), 3) for p, (lo, hi) in PERIODS.items()},
               configs=results, winners=winners, admitted=admitted, baskets=bres, base_legs=legs_rep)
    out.mkdir(parents=True, exist_ok=True)
    (out / "side_carry.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    ser = pd.DataFrame(series)
    for k in ("A", "B", "C"):
        ser[k] = legs[k]
    ser["mkt_sideways"] = mkt_sw.reindex(ser.index).fillna(False).astype(float)
    ser.to_parquet(out / "leg_series.parquet")
    print(json.dumps(dict(winners=winners, admitted=admitted), indent=1))
    for k, v in bres.items():
        print(k, {p: (v[p]["total_pct"], v[p]["sharpe"], v[p]["max_dd_pct"], v[p]["sideways_days_pnl_pct"], v[p]["non_sideways_days_pnl_pct"]) for p in PERIODS})


if __name__ == "__main__":
    main()
