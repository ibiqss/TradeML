"""Crowd signal sources C1-C7 vs the P1 crowd contrarian baseline (same execution, imported functions).

Plan: analysis/strategy_factory/ideas/agent_crowd_sources_20261013/PLAN.md (written before outcomes). Exploration only.

Usage: python tools/agent_crowd_sources_study.py OUT_DIR
"""
from __future__ import annotations

import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import agent_positioning_study as ap  # noqa: E402

warnings.filterwarnings("ignore")
SYMBOLS = ap.SYMBOLS
SPLIT, END, LAST3 = ap.SPLIT, ap.END, ap.LAST3
COMMON = pd.Timestamp("2023-03-01", tz="UTC")
OWN = {"P1": pd.Timestamp("2022-03-01", tz="UTC"), "C1": COMMON, "C2": COMMON, "C3": pd.Timestamp("2022-09-01", tz="UTC"),
       "C4": COMMON, "C5": pd.Timestamp("2022-03-01", tz="UTC"), "C6": pd.Timestamp("2022-03-01", tz="UTC"),
       "C7": pd.Timestamp("2022-09-01", tz="UTC")}
NAMES = {"C1": "C1_toptrader_account_level", "C2": "C2_toptrader_position_level", "C3": "C3_taker_aggression",
         "C4": "C4_crowd_minus_toptrader_account", "C5": "C5_levered_crowd", "C6": "C6_crowd_change", "C7": "C7_composite"}
# (values, categorical?)
GRIDS = {
    "C1": dict(dir=(("contra", "follow"), True), L=((24, 72), False), k=((0.5, 1.0, 1.5), False)),
    "C2": dict(dir=(("contra", "follow"), True), L=((24, 72), False), k=((0.5, 1.0, 1.5), False)),
    "C3": dict(dir=(("contra", "follow"), True), L=((24, 72), False), k=((0.5, 1.0, 1.5), False)),
    "C4": dict(L=((24, 72), False), k=((0.5, 1.0, 1.5), False)),
    "C5": dict(conf=(("funding", "oi"), True), k=((0.5, 1.0), False), t=((0.0, 0.5), False)),
    "C6": dict(H=((72, 168), False), k=((0.25, 0.5, 1.0), False)),
    "C7": dict(k=((0.25, 0.5, 0.75, 1.0), False)),
}
P1_PARAMS = dict(L=24, k=0.5)


def extras(s, f, grid):
    m = cc.read(cc.SNAP / f"futures_context/{s}USDT_metrics_5m.parquet", ["count_toptrader_long_short_ratio", "sum_taker_long_short_vol_ratio"],
                time_col="create_time", shift=pd.Timedelta(minutes=5))
    f["ta_z"] = cc.z(cc.known(m["count_toptrader_long_short_ratio"].dropna(), grid))
    tk = m["sum_taker_long_short_vol_ratio"].dropna()
    tk = tk[tk > 0]
    tk_h = np.log(cc.known(tk.groupby(tk.index.ceil("h")).mean(), grid))
    for L in (24, 72):
        f[f"tk_z_{L}"] = cc.z(tk_h.rolling(L, min_periods=L // 2).mean())
    f["c24"] = ap.mean_l(f["global_ls_z"], 24)
    for H in (72, 168):
        f[f"dc_{H}"] = f["c24"] - f["c24"].shift(H)
    comp = pd.concat([f["c24"], cc.z(f["dc_72"]), f["tk_z_24"]], axis=1)
    f["comp"] = comp.mean(axis=1).where(comp.notna().sum(axis=1) >= 2)
    return f


def threshold(x, k, sign):
    """sign=-1 contrarian: short if x>k, long if x<-k."""
    side = pd.Series(0.0, index=x.index)
    side[x > k], side[x < -k] = sign, -sign
    return side


def signal(cand, f, p):
    d = -1 if p.get("dir", "contra") == "contra" else 1
    if cand == "P1":
        return ap.signal("P1_crowd_contrarian", f, p)
    if cand == "C1":
        return threshold(ap.mean_l(f["ta_z"], p["L"]), p["k"], d)
    if cand == "C2":
        return threshold(ap.mean_l(f["toptrader_z"], p["L"]), p["k"], d)
    if cand == "C3":
        return threshold(f[f"tk_z_{p['L']}"], p["k"], d)
    if cand == "C4":
        return threshold(ap.mean_l(f["global_ls_z"] - f["ta_z"], p["L"]), p["k"], -1)
    if cand == "C5":
        base = threshold(f["c24"], p["k"], -1)
        if p["conf"] == "funding":
            keep = ((base < 0) & (f["funding_z"] > p["t"])) | ((base > 0) & (f["funding_z"] < -p["t"]))
        else:
            keep = f["oi_72h_z"] > p["t"]
        return base.where(keep, 0.0)
    if cand == "C6":
        return threshold(f[f"dc_{p['H']}"], p["k"], -1)
    if cand == "C7":
        return threshold(f["comp"], p["k"], -1)
    raise ValueError(cand)


def win(r, lo, hi):
    return r[(r.index >= lo) & (r.index < hi)]


def coin_ret(cp, lo, hi):
    return {s: round(float(((1 + win(cp[s], lo, hi)).prod() - 1) * 100), 1) for s in SYMBOLS}


def corr(a, b, lo, hi):
    x, y = ap.daily(win(a, lo, hi)), ap.daily(win(b, lo, hi))
    return round(float(x.corr(y)), 2)


def report(frames, run, p1r, own_lo):
    r, cp, tr, w = run
    out = dict(own_selection_window=str(own_lo.date()),
               selection_own=ap.summary(r, tr, own_lo, SPLIT), selection_common=ap.summary(r, tr, COMMON, SPLIT),
               test_last11=ap.summary(r, tr, SPLIT, END), last3m=ap.summary(r, tr, LAST3, END),
               side_split_selection_own=ap.side_split(frames, w, own_lo, SPLIT), side_split_test=ap.side_split(frames, w, SPLIT, END),
               per_coin_selection_own_pct=coin_ret(cp, own_lo, SPLIT), per_coin_test_pct=coin_ret(cp, SPLIT, END),
               exposure_test=ap.exposure(w, SPLIT, END))
    if p1r is not None:
        out["corr_with_P1"] = dict(common=corr(r, p1r, COMMON, SPLIT), test=corr(r, p1r, SPLIT, END), last3m=corr(r, p1r, LAST3, END))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, grid = cc.build()
    for s in SYMBOLS:
        frames[s] = extras(s, frames[s][frames[s].index < END].copy(), grid[grid < END])
    idx = frames["BTC"].index

    def run(cand, p):
        w = {s: ap.to_weights(signal(cand, frames[s], p), idx) for s in SYMBOLS}
        r, cp, tr = ap.run_weights(frames, w)
        return r, cp, tr, w

    p1 = run("P1", P1_PARAMS)
    res = dict(schema_version="agent_crowd_sources_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
               plan="analysis/strategy_factory/ideas/agent_crowd_sources_20261013/PLAN.md",
               windows=dict(common_selection=[str(COMMON.date()), str(SPLIT.date())], test=[str(SPLIT.date()), str(END)], last3m=[str(LAST3.date()), str(END)]),
               P1_baseline=dict(params=P1_PARAMS, sel_sharpe_common=round(ap.sharpe(ap.daily(win(p1[0], COMMON, SPLIT))), 2), **report(frames, p1, None, OWN["P1"])),
               candidates={})
    chosen = {}
    for cand, g in GRIDS.items():
        keys = list(g)
        pts = {}
        for ix in itertools.product(*(range(len(g[k][0])) for k in keys)):
            p = {k: g[k][0][i] for k, i in zip(keys, ix)}
            rr = run(cand, p)
            pts[ix] = dict(params=p, run=rr, sel=ap.sharpe(ap.daily(win(rr[0], COMMON, SPLIT))),
                           trades=ap.summary(rr[0], rr[2], COMMON, SPLIT)["trades"])

        def plateau(ix):
            vals = [pts[ix]["sel"]]
            for j, k in enumerate(keys):
                if g[k][1]:
                    continue
                for st in (-1, 1):
                    nb = list(ix)
                    nb[j] += st
                    if 0 <= nb[j] < len(g[k][0]):
                        vals.append(pts[tuple(nb)]["sel"])
            return float(np.median(vals))
        order = sorted(pts, key=plateau, reverse=True)
        elig = [ix for ix in order if pts[ix]["trades"] >= 30]
        ch = elig[0] if elig else order[0]
        c = pts[ch]
        chosen[cand] = c
        tests = []
        gridrows = []
        for ix, p in pts.items():
            t = ap.summary(p["run"][0], p["run"][2], SPLIT, END)
            tests.append(t["total_pct"])
            gridrows.append(dict(p["params"], sel_sharpe_common=round(p["sel"], 2), plateau=round(plateau(ix), 2), sel_trades_common=p["trades"],
                                 test_total_pct=t["total_pct"], test_sharpe=t["sharpe"], test_max_dd_pct=t["max_dd_pct"], test_trades=t["trades"],
                                 last3m_pct=ap.summary(p["run"][0], p["run"][2], LAST3, END)["total_pct"],
                                 corr_P1_common=corr(p["run"][0], p1[0], COMMON, SPLIT)))
        res["candidates"][NAMES[cand]] = dict(
            chosen=c["params"], plateau_sel_sharpe_common=round(plateau(ch), 2), sel_sharpe_common=round(c["sel"], 2),
            **report(frames, c["run"], p1[0], OWN[cand]),
            grid_test_last11=dict(median_pct=round(float(np.median(tests)), 1), positive_share=round(float(np.mean(np.array(tests) > 0)), 2),
                                  min_pct=round(float(min(tests)), 1), max_pct=round(float(max(tests)), 1)),
            position_at_data_end={s: int(c["run"][3][s].iloc[-1]) for s in SYMBOLS},
            grid=gridrows)
    cands = res["candidates"]
    best = max(cands, key=lambda n: cands[n]["plateau_sel_sharpe_common"])
    res["best_source_preregistered"] = dict(name=best, beats_P1_in_common_selection=cands[best]["sel_sharpe_common"] > res["P1_baseline"]["sel_sharpe_common"])
    pool = [n for n in cands if cands[n]["sel_sharpe_common"] >= 0.5]
    if pool:
        comp = min(pool, key=lambda n: cands[n]["corr_with_P1"]["common"])
        key = [k for k, v in NAMES.items() if v == comp][0]
        cw = {s: (p1[3][s] + chosen[key]["run"][3][s]) / 2 for s in SYMBOLS}
        r, cp, tr = ap.run_weights(frames, cw)
        res["BLEND_P1_plus_complement"] = dict(complement=comp, selection_common=ap.summary(r, tr, COMMON, SPLIT), selection_from_2022_03=ap.summary(r, tr, OWN["P1"], SPLIT),
                                                test_last11=ap.summary(r, tr, SPLIT, END), last3m=ap.summary(r, tr, LAST3, END),
                                                per_coin_test_pct=coin_ret(cp, SPLIT, END))
    else:
        res["BLEND_P1_plus_complement"] = dict(complement=None, note="no candidate with common-window Sharpe >= 0.5")
    bh = sum(ap.W * (frames[s]["close"].shift(-1) / frames[s]["close"] - 1).shift(1).fillna(0.0) for s in SYMBOLS)
    res["buy_hold"] = {lab: ap.summary(bh, [], lo, hi) for lab, lo, hi in (("selection_common", COMMON, SPLIT), ("test_last11", SPLIT, END), ("last3m", LAST3, END))}
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    brief = {k: v for k, v in res.items() if k != "candidates"}
    brief["candidates"] = {n: {k: v for k, v in h.items() if k not in ("grid", "side_split_selection_own", "exposure_test")} for n, h in cands.items()}
    print(json.dumps(brief, indent=1, default=str))


if __name__ == "__main__":
    main()
