"""Crowd contrarian (P1) side selection by causal regime + blends with TSMOM / TREND_LONG / COMBO books.

Plan: analysis/strategy_factory/ideas/agent_crowd_blend_20261013/PLAN.md (written before outcomes). Exploration only.
Reuses tools/agent_positioning_study.py (imported, unchanged) for P1 execution.

Usage: python tools/agent_crowd_blend_study.py OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import agent_positioning_study as aps  # noqa: E402

warnings.filterwarnings("ignore")
SYMBOLS, START, SPLIT, END, LAST3 = aps.SYMBOLS, aps.START, aps.SPLIT, aps.END, aps.LAST3
HOUR = pd.Timedelta(hours=1)
LIB = ROOT / "analysis/strategy_factory/ideas/strategy_rotation_20261013/library.parquet"
POS_RESULTS = ROOT / "analysis/strategy_factory/ideas/agent_positioning_20261013/results.json"
DAY_END = pd.Timestamp("2026-10-10", tz="UTC")  # last full holding day (known times up to 2026-10-11 00:00)
WINDOWS = (("selection", START, SPLIT), ("test_last11", SPLIT, DAY_END + pd.Timedelta(days=1)), ("last3m", LAST3, DAY_END + pd.Timedelta(days=1)))
FILTERS = ("F_RET7", "F_RET28", "F_RET56", "F_TSMOM", "F_MA200", "F_MA200_BTC", "F_WEEKLY")
QS = (0.0, 0.5)


# ---------- regimes ----------
def weekly_structure(f):
    c = f["close"]
    lab = (c.index - HOUR).normalize()
    lab = lab - pd.to_timedelta(lab.dayofweek, unit="D")
    g = c.groupby(lab)
    hi, lo = g.max(), g.min()
    st = pd.Series(0.0, index=hi.index)
    st[(hi > hi.shift(1)) & (lo > lo.shift(1))] = 1.0
    st[(hi < hi.shift(1)) & (lo < lo.shift(1))] = -1.0
    st.index = st.index + pd.Timedelta(days=7)  # known when the week completes (Monday 00:00 known time)
    st = st[st.index <= c.index[-1]]
    return st.reindex(c.index, method="ffill").fillna(0.0)


def ma200(f):
    c = f["close"]
    return np.sign(c - c.rolling(200 * 24, min_periods=60 * 24).mean()).fillna(0.0)


def regimes(frames):
    out = {}
    btc_ma = ma200(frames["BTC"])
    for s in SYMBOLS:
        f = frames[s]
        c = f["close"]
        out[s] = pd.DataFrame(dict(
            F_RET7=np.sign(f["ret_7d"]).fillna(0.0), F_RET28=np.sign(f["ret_28d"]).fillna(0.0),
            F_RET56=np.sign(np.log(c / c.shift(56 * 24))).fillna(0.0), F_TSMOM=np.sign(f["tsmom"]).fillna(0.0),
            F_MA200=ma200(f), F_MA200_BTC=btc_ma.reindex(f.index).fillna(0.0), F_WEEKLY=weekly_structure(f),
            score=f["tsmom"].fillna(0.0)), index=f.index)
    return out


def p1_side(f):
    return aps.signal("P1_crowd_contrarian", f, dict(L=24, k=0.5))


def filtered_side(s_side, g, q):
    against = (g != 0) & (np.sign(g) != s_side) & (s_side != 0)
    return s_side.where(~against, q * s_side)


# ---------- daily stats ----------
def dly(r):
    return (1 + r).groupby((r.index - HOUR).floor("D")).prod() - 1


def stats(d, lo, hi):
    x = d[(d.index >= lo) & (d.index < hi)]
    if len(x) < 3:
        return {}
    eq = (1 + x).cumprod()
    dd = eq / eq.cummax() - 1
    yrs = len(x) / 365
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if eq.iloc[-1] > 0 else -1
    ulcer = math.sqrt(float((dd ** 2).mean()))
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), sharpe=round(aps.sharpe(x), 2),
                max_dd_pct=round(float(dd.min() * 100), 1), vol_pct=round(float(x.std() * math.sqrt(365) * 100), 1),
                cagr_pct=round(float(cagr * 100), 1), ulcer_pct=round(ulcer * 100, 2), martin=round(float(cagr / ulcer), 2) if ulcer > 0 else None)


def by_year(d):
    x = d[d.index >= START]
    return {str(y): round(float(((1 + g).prod() - 1) * 100), 1) for y, g in x.groupby(x.index.year)}


def all_stats(d):
    return {lab: stats(d, lo, hi) for lab, lo, hi in WINDOWS} | {"by_year": by_year(d)}


def erc(cov, iters=500):
    n = len(cov)
    w = np.ones(n) / n
    for _ in range(iters):
        rc = w * (cov @ w)
        w = w * (rc.mean() / rc) ** 0.5
        w /= w.sum()
    return w


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, _ = aps.cc.build()
    for s in SYMBOLS:
        frames[s] = frames[s][frames[s].index < END]
    idx = frames["BTC"].index
    reg = regimes(frames)
    res = dict(schema_version="agent_crowd_blend_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
               plan="analysis/strategy_factory/ideas/agent_crowd_blend_20261013/PLAN.md")

    def crowd_report(weights):
        r, cp, tr = aps.run_weights(frames, weights)
        rep = {lab: aps.summary(r, tr, lo, hi) for lab, lo, hi in (("selection", START, SPLIT), ("test_last11", SPLIT, END), ("last3m", LAST3, END))}
        rep["side_split"] = {lab: aps.side_split(frames, weights, lo, hi) for lab, lo, hi in (("selection", START, SPLIT), ("test_last11", SPLIT, END), ("last3m", LAST3, END))}
        rep["daily"] = all_stats(dly(r))
        rep["per_coin_test_pct"] = {s: round(float(((1 + cp[s][(idx >= SPLIT) & (idx < END)]).prod() - 1) * 100), 1) for s in SYMBOLS}
        rep["position_at_data_end"] = {s: round(float(weights[s].iloc[-1]), 2) for s in SYMBOLS}
        return rep, r

    # ---- P1 baseline ----
    p1_sides = {s: p1_side(frames[s]) for s in SYMBOLS}
    p1_w = {s: aps.to_weights(p1_sides[s], idx) for s in SYMBOLS}
    p1_rep, p1_r = crowd_report(p1_w)
    res["P1"] = p1_rep

    # ---- Q1 grid ----
    grid, grid_r, grid_w = {}, {}, {}
    pts = [(fl, q) for fl in FILTERS for q in QS] + [("F_TSMOM_CONT", None)]
    for fl, q in pts:
        if fl == "F_TSMOM_CONT":
            w = {s: aps.to_weights(p1_sides[s] * (1 + p1_sides[s] * reg[s]["score"]) / 2, idx) for s in SYMBOLS}
        else:
            w = {s: aps.to_weights(filtered_side(p1_sides[s], reg[s][fl], q), idx) for s in SYMBOLS}
        key = fl if q is None else f"{fl}_q{q}"
        rep, r = crowd_report(w)
        grid[key], grid_r[key], grid_w[key] = rep, r, w
        print(key, rep["selection"]["sharpe"], flush=True)
    fam = {}
    for fl in FILTERS + ("F_TSMOM_CONT",):
        keys = [k for k in grid if k == fl or k.startswith(fl + "_q")]
        fam[fl] = float(np.mean([grid[k]["daily"]["selection"]["sharpe"] for k in keys]))
    eligible = [fl for fl in sorted(fam, key=fam.get, reverse=True) if fl != "F_RET7"]
    pick = None
    for fl in eligible:
        keys = sorted([k for k in grid if k == fl or k.startswith(fl + "_q")], key=lambda k: grid[k]["daily"]["selection"]["sharpe"], reverse=True)
        keys = [k for k in keys if grid[k]["selection"]["trades"] >= 30]
        if keys:
            pick = keys[0]
            break
    pk = grid[pick]
    ss = pk["side_split"]
    solved = all(ss[w][leg]["total_pct"] > 0 for w in ("selection", "test_last11") for leg in ("long_only", "short_only"))
    res["Q1"] = dict(family_score_sel_sharpe={k: round(v, 3) for k, v in fam.items()}, pick=pick,
                     pick_beats_p1_selection=bool(pk["daily"]["selection"]["sharpe"] > p1_rep["daily"]["selection"]["sharpe"]),
                     regime_problem_solved=bool(solved), grid=grid)

    # ---- books ----
    combo_chosen = {n: h["chosen"] for n, h in json.loads(POS_RESULTS.read_text(encoding="utf-8"))["hypotheses"].items()}
    cw = {s: sum(aps.to_weights(aps.signal(n, frames[s], p), idx) for n, p in combo_chosen.items()) / len(combo_chosen) for s in SYMBOLS}
    combo_rep, combo_r = crowd_report(cw)
    res["COMBO"] = {k: v for k, v in combo_rep.items() if k != "side_split"} | {"side_split": combo_rep["side_split"]}
    ts_w = {}
    for s in SYMBOLS:
        c = frames[s]["close"]
        rv30 = np.log(c).diff().rolling(720, min_periods=360).std() * math.sqrt(24 * 365)
        ts_w[s] = aps.to_weights((frames[s]["tsmom"] * (0.30 / rv30).clip(upper=1.0)).fillna(0.0), idx)
    ts_r, _, ts_tr = aps.run_weights(frames, ts_w)
    lib = pd.read_parquet(LIB, columns=["ARCH_TREND_LONG"])["ARCH_TREND_LONG"]
    days = pd.date_range(START, DAY_END, freq="D", tz="UTC")
    books = pd.DataFrame(dict(CROWD=dly(p1_r).reindex(days).fillna(0.0), COMBO=dly(combo_r).reindex(days).fillna(0.0),
                              TSMOM=dly(ts_r).reindex(days).fillna(0.0), TREND_LONG=lib.reindex(days).fillna(0.0),
                              Q1_PICK=dly(grid_r[pick]).reindex(days).fillna(0.0)))
    bh = sum(aps.W * (frames[s]["close"].shift(-1) / frames[s]["close"] - 1).shift(1).fillna(0.0) for s in SYMBOLS)
    books_extra = dict(BUY_HOLD=dly(bh).reindex(days).fillna(0.0))
    res["books"] = {b: all_stats(books[b]) for b in books} | {b: all_stats(v) for b, v in books_extra.items()}
    res["books"]["TSMOM"]["trades_test"] = len([t for t in ts_tr if t["entry_time"] >= SPLIT])
    sel = books[books.index < SPLIT]
    tst = books[books.index >= SPLIT]
    res["correlations"] = dict(selection=sel.corr().round(2).to_dict(), test_last11=tst.corr().round(2).to_dict(),
                               last3m=books[books.index >= LAST3].corr().round(2).to_dict())

    # ---- Q2 blends ----
    sets = dict(B1=["CROWD", "TSMOM"], B2=["CROWD", "TREND_LONG"], B3=["CROWD", "TSMOM", "TREND_LONG"],
                B4=["COMBO", "TSMOM"], B5=["COMBO", "TSMOM", "TREND_LONG"])
    p1_vol = sel["CROWD"].std()
    blends = {}

    def blend(members, w, eligible_=True):
        d = (books[members] * w).sum(axis=1)
        scale = p1_vol / d[d.index < SPLIT].std()
        rep = dict(members=members, weights=[round(float(x), 3) for x in w], eligible=eligible_, **all_stats(d),
                   vol_matched=dict(scale=round(float(scale), 2), **{lab: stats(d * scale, lo, hi) for lab, lo, hi in WINDOWS}))
        return rep, d

    blend_d = {}
    for b, m in sets.items():
        sv = sel[m].std().to_numpy()
        ws = dict(EW=np.ones(len(m)) / len(m), IV=(1 / sv) / (1 / sv).sum())
        if len(m) == 3:
            ws["ERC"] = erc(sel[m].cov().to_numpy())
        for k, w in ws.items():
            blends[f"{b}_{k}"], blend_d[f"{b}_{k}"] = blend(m, w)
    sv = sel[["Q1_PICK", "TSMOM"]].std().to_numpy()
    blends["X_Q1PICK_TSMOM_IV"], blend_d["X_Q1PICK_TSMOM_IV"] = blend(["Q1_PICK", "TSMOM"], (1 / sv) / (1 / sv).sum(), eligible_=False)
    elig = [k for k in blends if blends[k]["eligible"]]
    bpick = max(elig, key=lambda k: blends[k]["selection"]["sharpe"])
    smooth = max(elig, key=lambda k: blends[k]["selection"]["martin"] or -9)
    res["Q2"] = dict(pick_by_sel_sharpe=bpick, smoothest_by_sel_martin=smooth, blends=blends)
    bdf = pd.DataFrame({k: blend_d[k] for k in (bpick, smooth)} | {"CROWD": books["CROWD"]})
    res["Q2"]["pick_corr_test"] = bdf[bdf.index >= SPLIT].corr().round(2).to_dict()
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    pd.concat([books, pd.DataFrame(blend_d)], axis=1).to_parquet(out / "daily_books.parquet")
    print("Q1 pick", pick, "solved", solved, "Q2 pick", bpick, "smooth", smooth)


if __name__ == "__main__":
    main()
