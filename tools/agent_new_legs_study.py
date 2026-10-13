"""New basket legs study (agent_new_legs_20261013). Exploration only, not evidence.

Rules fixed in analysis/strategy_factory/ideas/agent_new_legs_20261013/PLAN.md before outcomes were computed.
Reuses tools/combo_context_study.build() (causal hourly frames, known-time index) and tools/crowd_basket.py (A, B, metrics, erc).

Usage: python tools/agent_new_legs_study.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import crowd_basket as cb  # noqa: E402

SEL0, SPLIT, END, L3 = cb.SEL0, cb.SPLIT, cb.END, cb.L3
COST = 0.001
ANN = math.sqrt(8760)
SYMS = cc.SYMBOLS
LIB_T = 3.6


def hourly_pnl(f, daily_w, carry=False, spot=None):
    """daily_w: weights on hour-0 rows (per-coin equity fraction). Held from the next hour, 24 h."""
    pos = daily_w.reindex(f.index).where(f.index.hour == 0).ffill().fillna(0.0)
    held = pos.shift(1).fillna(0.0)
    r = f["close"].pct_change().fillna(0.0)
    turn = held.diff().abs().fillna(0.0)
    if carry:
        rs = (spot / spot.shift(1) - 1).fillna(0.0)
        return held * (rs - r + f["fund_hourly"]) - turn * 2 * COST, held
    return held * r - turn * COST - held * f["fund_hourly"], held


def to_daily(parts):
    p = pd.concat(parts, axis=1).sum(axis=1)
    return p.groupby(p.index.floor("D")).sum()


def daily_rows(f):
    return f[f.index.hour == 0]


def prepare(frames, grid):
    extra = {}
    for s in SYMS:
        f = frames[s]
        lr = np.log(f["close"]).diff()
        rv30 = lr.rolling(720, min_periods=360).std() * ANN
        rv90 = lr.rolling(2160, min_periods=1080).std() * ANN
        dv = f["dvol_minus_rv30"] + rv30
        spot = cc.known(cc.read(cc.SNAP / f"spot_historical/{s}USDT_1h.parquet", ["close"], shift=cc.HOUR)["close"], grid)
        extra[s] = dict(rv30=rv30, rv90=rv90, dv=dv, spot=spot)
    for s in SYMS:
        e = extra[s]
        e["iv"] = e["dv"] if s != "SOL" else extra["BTC"]["dv"] * e["rv90"] / extra["BTC"]["rv90"]
        e["vrp"] = e["iv"] - e["rv30"]
    return extra


# ---------- candidate legs: each returns (daily pnl, active-days series) ----------

def leg_carry(frames, extra, theta):
    parts, act = [], []
    for s in SYMS:
        f = frames[s]
        d = daily_rows(f)
        f7 = d["funding_7d"]
        state, on = 0.0, []
        for v in f7.to_numpy():
            if not np.isfinite(v) or v < 0:
                state = 0.0
            elif v * 365 / 7 >= theta:
                state = 1.0
            on.append(state)
        w = pd.Series(on, index=d.index) / 3
        p, held = hourly_pnl(f, w, carry=True, spot=extra[s]["spot"])
        parts.append(p)
        act.append(held)
    return to_daily(parts), to_daily(act)


def leg_signal(frames, sigs):
    parts, act = [], []
    for s in SYMS:
        p, held = hourly_pnl(frames[s], sigs[s].fillna(0.0) / 3)
        parts.append(p)
        act.append(held.abs())
    return to_daily(parts), to_daily(act)


def sig_vrp(frames, extra, L):
    out = {}
    for s in SYMS:
        d = daily_rows(frames[s])
        vrp = extra[s]["vrp"].reindex(d.index)
        ret = d["ret_72h"] if L == "72h" else d["ret_7d"]
        out[s] = pd.Series(np.where(vrp < 0, -np.sign(ret), 0.0), index=d.index).fillna(0.0)
    return out


def sig_liq(frames, k, H):
    out = {}
    for s in SYMS:
        d = daily_rows(frames[s])
        ev = pd.Series(np.where((d["ret_24h_z"] <= -k) & (d["oi_24h_z"] <= -1), 1.0,
                                np.where((d["ret_24h_z"] >= k) & (d["oi_24h_z"] <= -1), -1.0, np.nan)), index=d.index)
        out[s] = (ev.ffill(limit=H - 1) if H > 1 else ev).fillna(0.0)
    return out


def sig_wknd(frames):
    out = {}
    for s in SYMS:
        d = daily_rows(frames[s])
        r48 = np.log(d["close"] / frames[s]["close"].shift(48).reindex(d.index))
        out[s] = pd.Series(np.where(d.index.dayofweek == 0, -np.sign(r48), 0.0), index=d.index).fillna(0.0)
    return out


def sig_xs(frames, L, mode):
    idx = daily_rows(frames["BTC"]).index
    R = pd.DataFrame({s: np.log(frames[s]["close"] / frames[s]["close"].shift(L * 24)).reindex(idx) for s in SYMS})
    rank = R.rank(axis=1)
    sgn = 1.0 if mode == "mom" else -1.0
    W = pd.DataFrame(0.0, index=idx, columns=list(SYMS))
    W[rank == 3] = sgn
    W[rank == 1] = -sgn
    W[R.isna().any(axis=1)] = 0.0
    return {s: W[s] for s in SYMS}


# ---------- evaluation ----------

def sharpe(x):
    return float(x.mean() / x.std() * math.sqrt(365)) if x.std() > 0 else 0.0


def sel(x):
    return x[(x.index >= SEL0) & (x.index < SPLIT)]


def eval_leg(name, pnl, active, legs, base_ew_sh, base_erc_sh):
    df = legs.copy()
    df["L"] = pnl.reindex(df.index).fillna(0.0)
    s = sel(df)
    bsk = s[["A", "B", "C"]].mean(axis=1)
    corr = float(s["L"].corr(bsk))
    ew = s[["A", "B", "C", "L"]].mean(axis=1)
    w = cb.erc(s[["A", "B", "C", "L"]].cov().to_numpy())
    erc_d = s[["A", "B", "C", "L"]] @ w
    act_days = int((sel(active.reindex(df.index).fillna(0.0)).abs() > 1e-12).sum())
    sh = sharpe(s["L"])
    checks = dict(sharpe_pos=sh > 0, active_ge30=act_days >= 30, corr_lt_0_3=corr < 0.3,
                  ew_improves=sharpe(ew) > base_ew_sh, erc_improves=sharpe(erc_d) > base_erc_sh)
    return dict(name=name, sel_sharpe=round(sh, 3), sel_active_days=act_days, corr_basket_sel=round(corr, 3),
                ew4_sel_sharpe=round(sharpe(ew), 3), erc4_sel_sharpe=round(sharpe(erc_d), 3), erc4_weights=[round(float(x), 3) for x in w],
                eligible=all(checks.values()), checks=checks,
                selection=cb.metrics(df["L"], SEL0, SPLIT), test=cb.metrics(df["L"], SPLIT, END), last3m=cb.metrics(df["L"], L3, END))


def report(d):
    return dict(selection=cb.metrics(d, SEL0, SPLIT), test=cb.metrics(d, SPLIT, END), last3m=cb.metrics(d, L3, END))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, grid = cc.build()
    print("built", flush=True)
    extra = prepare(frames, grid)
    lib = pd.read_parquet(ROOT / "analysis/strategy_factory/ideas/strategy_rotation_20261013/library.parquet")
    lib.index = pd.DatetimeIndex(lib.index)
    lib.index = lib.index.tz_localize("UTC") if lib.index.tz is None else lib.index.tz_convert("UTC")
    legs = pd.DataFrame(dict(A=cb.daily_book(frames, cb.crowd_ma200), B=cb.daily_book(frames, cb.top_follow), C=lib["ARCH_TREND_LONG"])).fillna(0.0)
    legs = legs[(legs.index >= SEL0) & (legs.index < END)]
    s0 = sel(legs)
    base_ew = legs.mean(axis=1)
    w_base = cb.erc(s0.cov().to_numpy())
    base_erc = legs @ w_base
    base_ew_sh, base_erc_sh = sharpe(sel(base_ew)), sharpe(sel(base_erc))
    print("base EW sel sharpe", round(base_ew_sh, 3), "ERC", round(base_erc_sh, 3), flush=True)

    fam = {"CARRY": {}, "VRP_FADE": {}, "LIQ_REV": {}, "WKND_REV": {}, "XS": {}, "ARCH": {}}
    for th in (0.05, 0.10):
        fam["CARRY"][f"CARRY_open{int(th * 100)}"] = leg_carry(frames, extra, th)
    for L in ("72h", "7d"):
        fam["VRP_FADE"][f"VRP_FADE_{L}"] = leg_signal(frames, sig_vrp(frames, extra, L))
    for k in (1.5, 2.0):
        for H in (1, 3):
            fam["LIQ_REV"][f"LIQ_REV_k{k}_H{H}"] = leg_signal(frames, sig_liq(frames, k, H))
    fam["WKND_REV"]["WKND_REV_mon"] = leg_signal(frames, sig_wknd(frames))
    for L in (7, 28):
        for m in ("mom", "rev"):
            fam["XS"][f"XS_{m}_{L}d"] = leg_signal(frames, sig_xs(frames, L, m))
    for c in ("ARCH_TREND", "ARCH_MEAN_REV", "ARCH_BREAKOUT", "ARCH_CARRY"):
        fam["ARCH"][c] = (lib[c], lib[c])

    results, winners, series = {}, {}, {}
    for fname, cfgs in fam.items():
        rows = []
        for name, (pnl, act) in cfgs.items():
            r = eval_leg(name, pnl, act, legs, base_ew_sh, base_erc_sh)
            rows.append(r)
            series[name] = pnl.reindex(legs.index).fillna(0.0)
            print(fname, name, r["sel_sharpe"], r["corr_basket_sel"], r["ew4_sel_sharpe"], r["erc4_sel_sharpe"], r["eligible"],
                  (r["test"]["total_pct"], r["test"]["sharpe"]), flush=True)
        results[fname] = rows
        el = [r for r in rows if r["eligible"]]
        if el:
            winners[fname] = max(el, key=lambda r: r["sel_sharpe"])

    years = (SPLIT - SEL0).days / 365.25
    screen = []
    for c in lib.columns:
        r = eval_leg(c, lib[c], lib[c], legs, base_ew_sh, base_erc_sh)
        t = r["sel_sharpe"] * math.sqrt(years)
        r["t"] = round(t, 2)
        r["admissible"] = bool(r["eligible"] and t > LIB_T)
        screen.append(dict(name=c, sel_sharpe=r["sel_sharpe"], corr=r["corr_basket_sel"], t=r["t"], eligible=r["eligible"], admissible=r["admissible"],
                           test_total=r["test"]["total_pct"], test_sharpe=r["test"]["sharpe"]))
        series[c] = lib[c].reindex(legs.index).fillna(0.0)
        if r["admissible"]:
            cur = winners.get("LIB_SCREEN")
            if cur is None or r["sel_sharpe"] > cur["sel_sharpe"]:
                winners["LIB_SCREEN"] = r
    screen.sort(key=lambda r: -r["sel_sharpe"])

    # greedy combination
    order = sorted(winners.values(), key=lambda r: -r["ew4_sel_sharpe"])
    chosen = []
    cur_ew, cur_erc = base_ew_sh, base_erc_sh
    log = []
    for r in order:
        if len(chosen) >= 3:
            break
        cols = ["A", "B", "C"] + [c["name"] for c in chosen] + [r["name"]]
        df = legs.copy()
        for c in cols[3:]:
            df[c] = series[c]
        sd = sel(df[cols])
        ew_sh = sharpe(sd.mean(axis=1))
        erc_sh = sharpe(sd @ cb.erc(sd.cov().to_numpy()))
        keep = ew_sh > cur_ew and erc_sh > cur_erc
        log.append(dict(candidate=r["name"], ew_sel_sharpe=round(ew_sh, 3), erc_sel_sharpe=round(erc_sh, 3), kept=keep))
        if keep:
            chosen.append(r)
            cur_ew, cur_erc = ew_sh, erc_sh

    names = [c["name"] for c in chosen]
    full = legs.copy()
    for n in names:
        full[n] = series[n]
    cols = ["A", "B", "C"] + names
    new_ew = full[cols].mean(axis=1)
    w_new = cb.erc(sel(full[cols]).cov().to_numpy())
    new_erc = full[cols] @ w_new
    k_ew = float(sel(base_ew).std() / sel(new_ew).std())
    k_erc = float(sel(base_ew).std() / sel(new_erc).std())
    k_base_erc = float(sel(base_ew).std() / sel(base_erc).std())
    baskets = {
        "EW(A+B+C) current": report(base_ew),
        "ERC(A+B+C)": dict(weights=[round(float(x), 3) for x in w_base], **report(base_erc)),
        "ERC(A+B+C) scaled to EW(A+B+C) sel vol": dict(mult=round(k_base_erc, 3), **report(base_erc * k_base_erc)),
        "EW(new)": report(new_ew),
        "EW(new) scaled to EW(A+B+C) sel vol [PRIMARY]": dict(mult=round(k_ew, 3), **report(new_ew * k_ew)),
        "ERC(new)": dict(weights=dict(zip(cols, [round(float(x), 3) for x in w_new])), **report(new_erc)),
        "ERC(new) scaled to EW(A+B+C) sel vol": dict(mult=round(k_erc, 3), **report(new_erc * k_erc)),
        "EW(A+B+C) x2.02 (A-risk, as in crowd_basket RESULTS)": report(base_ew * 2.02),
        "EW(new) scaled to A sel vol": dict(mult=round(float(sel(legs["A"]).std() / sel(new_ew).std()), 3),
                                             **report(new_ew * float(sel(legs["A"]).std() / sel(new_ew).std()))),
    }
    corr_cols = ["A", "B", "C"] + names
    cdf = full[corr_cols].copy()
    cdf["EW(A+B+C)"] = base_ew
    res = dict(schema_version="agent_new_legs_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
               base=dict(ew_sel_sharpe=round(base_ew_sh, 3), erc_sel_sharpe=round(base_erc_sh, 3)),
               families=results, family_winners={k: v["name"] for k, v in winners.items()}, greedy_log=log, admitted=names,
               correlation=dict(selection=sel(cdf).corr().round(2).to_dict(),
                                test=cdf[cdf.index >= SPLIT].corr().round(2).to_dict()),
               baskets=baskets, library_screen_top20=screen[:20],
               library_screen_counts=dict(n=len(screen), eligible=sum(r["eligible"] for r in screen), admissible=sum(r["admissible"] for r in screen)))
    out.mkdir(parents=True, exist_ok=True)
    (out / "new_legs.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    pd.DataFrame({k: v for k, v in series.items() if k in names or not k.startswith(("IND_", "TSMOM_", "PB_"))}).assign(
        A=legs["A"], B=legs["B"], C=legs["C"]).to_parquet(out / "leg_series.parquet")
    print("winners", res["family_winners"])
    print("greedy", log)
    print("admitted", names)
    print("lib screen", res["library_screen_counts"])
    for k, v in baskets.items():
        print(k, {p: (v[p]["total_pct"], v[p]["sharpe"], v[p]["max_dd_pct"]) for p in ("selection", "test", "last3m")})


if __name__ == "__main__":
    main()
