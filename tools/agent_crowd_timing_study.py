"""Crowd contrarian (P1) — timing / exit / sizing / risk-overlay study.

Plan: analysis/strategy_factory/ideas/agent_crowd_timing_20261013/PLAN.md (written before outcomes). Exploration only.
Signal and execution are those of tools/agent_positioning_study.py P1 (imported, unchanged).

Usage: python tools/agent_crowd_timing_study.py OUT_DIR [CACHE_PICKLE]
"""
from __future__ import annotations

import itertools
import json
import math
import pickle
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
SYMBOLS = aps.SYMBOLS
START, SPLIT, END, LAST3 = aps.START, aps.SPLIT, aps.END, aps.LAST3
W = 1.0 / 3
MINHOLD = 24
TIE = 0.05
D_AX, L_AX, A_AX, B_AX = (24, 4, 1), (12, 24, 72), (0.5, 1.0), ("a", "a/2", "0")
COLS = ["close", "high", "low", "fund_hourly", "global_ls_z"]


def load(cache):
    if cache and Path(cache).exists():
        return pickle.loads(Path(cache).read_bytes())
    frames, _ = aps.cc.build()
    frames = {s: frames[s][frames[s].index < END][COLS].copy() for s in SYMBOLS}
    if cache:
        Path(cache).write_bytes(pickle.dumps(frames))
    return frames


def bval(a, lab):
    return {"a": a, "a/2": a / 2, "0": 0.0}[lab]


def engine(c, dec, a, b, start_i, close=None, atr=None, k_stop=None):
    """Per-coin side path in {-1,0,1}; side[i] is held from close[i] to close[i+1]."""
    n = len(c)
    side = np.zeros(n)
    cur, entry_i, entry_px, entry_atr, blocked = 0, -10**9, np.nan, np.nan, 0
    for i in range(start_i, n):
        if k_stop is not None and cur != 0 and np.isfinite(entry_atr):
            if (cur == 1 and close[i] <= entry_px - k_stop * entry_atr) or (cur == -1 and close[i] >= entry_px + k_stop * entry_atr):
                blocked, cur = cur, 0
        if dec[i]:
            ci = c[i]
            if not np.isfinite(ci):
                cur, blocked = 0, 0
            else:
                if blocked == 1 and ci > -b:
                    blocked = 0
                if blocked == -1 and ci < b:
                    blocked = 0
                new = cur
                if cur == 0:
                    if ci > a and blocked != -1:
                        new = -1
                    elif ci < -a and blocked != 1:
                        new = 1
                elif i - entry_i >= MINHOLD:
                    if cur == -1:
                        new = 1 if ci < -a else (0 if ci < b else -1)
                    else:
                        new = -1 if ci > a else (0 if ci > -b else 1)
                    if new == 1 and blocked == 1 or new == -1 and blocked == -1:
                        new = 0
                if new != cur:
                    cur = new
                    if cur != 0:
                        entry_i = i
                        if close is not None:
                            entry_px = close[i]
                            entry_atr = atr[i] if atr is not None else np.nan
        side[i] = cur
    return side


def features(frames, idx):
    out = {}
    for s in SYMBOLS:
        f = frames[s]
        lr = np.log(f["close"]).diff()
        sig30 = lr.rolling(720, min_periods=360).std()
        h24, l24, pc = f["high"].rolling(24).max(), f["low"].rolling(24).min(), f["close"].shift(24)
        tr24 = pd.concat([h24 - l24, (h24 - pc).abs(), (l24 - pc).abs()], axis=1).max(axis=1)
        atr = tr24.rolling(14 * 24, min_periods=7 * 24).mean()
        out[s] = dict(close=f["close"].to_numpy(), sig30=sig30.to_numpy(), atr=atr.to_numpy(),
                      c={L: aps.mean_l(f["global_ls_z"], L).to_numpy() for L in L_AX})
    return out


def dec_mask(idx, D):
    return (idx.hour % D == 0) if D > 1 else np.ones(len(idx), bool)


def sides(feat, idx, p, k_stop=None):
    dec = np.asarray(dec_mask(idx, p["D"]))
    st = int(np.searchsorted(idx, START))
    a, b = p["a"], bval(p["a"], p["b"])
    return {s: engine(feat[s]["c"][p["L"]], dec, a, b, st, feat[s]["close"], feat[s]["atr"], k_stop) for s in SYMBOLS}


def raw_size(scheme, fs, L, n):
    if scheme == "S0":
        return np.ones(n)
    absc = np.abs(fs["c"][L])
    inv = 1.0 / fs["sig30"]
    return {"S1": absc, "S2": inv, "S3": absc * inv}[scheme]


def sized(side, raw, kappa, idx):
    """Size set at entry and re-set at 00:00 UTC; mult = raw*kappa capped at 2."""
    n = len(side)
    mult = np.zeros(n)
    h0 = np.asarray(idx.hour == 0)
    m = 1.0
    for i in range(n):
        if side[i] != 0:
            if i == 0 or side[i - 1] != side[i] or h0[i]:
                v = raw[i] * kappa
                m = min(2.0, v) if np.isfinite(v) else m
            mult[i] = side[i] * m
    return mult


def apply_sizing(sd, feat, idx, scheme, L, kappa=None):
    n = len(idx)
    if scheme == "S0":
        return {s: sd[s].copy() for s in SYMBOLS}, 1.0
    sel = np.asarray((idx >= START) & (idx < SPLIT))
    if kappa is None:  # gross-matched to S0 on the selection window (selection data only)
        g0 = np.mean([np.abs(sd[s][sel]).mean() for s in SYMBOLS])
        un = {s: sized(sd[s], raw_size(scheme, feat[s], L, n), 1.0, idx) for s in SYMBOLS}
        g1 = np.mean([np.abs(un[s][sel]).mean() for s in SYMBOLS])
        kappa = g0 / g1
        for _ in range(20):  # account for the cap at 2
            w = {s: sized(sd[s], raw_size(scheme, feat[s], L, n), kappa, idx) for s in SYMBOLS}
            g = np.mean([np.abs(w[s][sel]).mean() for s in SYMBOLS])
            if abs(g / g0 - 1) < 0.002:
                break
            kappa *= g0 / g
    w = {s: sized(sd[s], raw_size(scheme, feat[s], L, n), kappa, idx) for s in SYMBOLS}
    return w, float(kappa)


def run(frames, w, cost=0.001):
    port, coin, trades, turn = None, {}, [], None
    for s in SYMBOLS:
        f = frames[s]
        mult = pd.Series(w[s], index=f.index)
        ww = mult * W
        r_next = (f["close"].shift(-1) / f["close"] - 1).fillna(0.0)
        fund_next = f["fund_hourly"].shift(-1).fillna(0.0)
        pnl = (ww * (r_next - fund_next)).shift(1).fillna(0.0)
        dw = ww.diff().abs().fillna(ww.abs())
        net = pnl - cost * dw
        coin[s] = net
        port = net if port is None else port + net
        turn = dw if turn is None else turn + dw
        sgn = np.sign(mult.to_numpy())
        unit = (np.sign(mult) * (r_next - fund_next)).to_numpy()
        i, n = 0, len(sgn)
        while i < n:
            if sgn[i] == 0:
                i += 1
                continue
            j = i
            while j + 1 < n and sgn[j + 1] == sgn[i]:
                j += 1
            trades.append(dict(symbol=s, side=int(sgn[i]), entry_time=f.index[i], hours=j - i + 1, ret=float(unit[i:j + 1].sum() - 2 * cost)))
            i = j + 1
    return port, coin, trades, turn


def stats(r, trades, turn, w, lo, hi):
    x = r[(r.index >= lo) & (r.index < hi)]
    eq = (1 + x).cumprod()
    d = aps.daily(x)
    tr = [t for t in trades if lo <= t["entry_time"] < hi]
    yrs = len(x) / (24 * 365)
    m = (r.index >= lo) & (r.index < hi)
    gross = float(np.mean([np.abs(w[s][np.asarray(m)]).mean() for s in SYMBOLS]) * 3 * W) if w is not None else None
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), sharpe=round(aps.sharpe(d), 2),
                max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1), trades=len(tr),
                win_rate=round(sum(t["ret"] > 0 for t in tr) / len(tr), 2) if tr else None,
                avg_trade_pct=round(float(np.mean([t["ret"] for t in tr]) * 100), 2) if tr else None,
                avg_hold_h=round(float(np.mean([t["hours"] for t in tr])), 1) if tr else None,
                turnover_per_year=round(float(turn[m].sum() / yrs), 1) if turn is not None else None,
                mean_gross=round(gross, 3) if gross is not None else None)


def full_report(frames, w, idx):
    out = {}
    r, coin, tr, turn = run(frames, w)
    r2, _, tr2, turn2 = run(frames, w, cost=0.002)
    for lab, lo, hi in (("selection", START, SPLIT), ("test_last11", SPLIT, END), ("last3m", LAST3, END)):
        out[lab] = stats(r, tr, turn, w, lo, hi)
        out[lab + "_20bps"] = {k: v for k, v in stats(r2, tr2, turn2, w, lo, hi).items() if k in ("total_pct", "sharpe", "max_dd_pct")}
        sides_ = {}
        for nm, keep in (("long_only", 1), ("short_only", -1)):
            ws = {s: np.where(np.sign(w[s]) == keep, w[s], 0.0) for s in SYMBOLS}
            rs, _, trs, ts = run(frames, ws)
            sides_[nm] = {k: v for k, v in stats(rs, trs, ts, ws, lo, hi).items() if k in ("total_pct", "sharpe", "max_dd_pct", "trades", "win_rate")}
        out[lab + "_by_side"] = sides_
        out[lab + "_by_coin_pct"] = {s: round(float(((1 + coin[s][(idx >= lo) & (idx < hi)]).prod() - 1) * 100), 1) for s in SYMBOLS}
    rr = r[r.index >= START]
    out["by_year_pct"] = {str(y): round(float(((1 + g).prod() - 1) * 100), 1) for y, g in rr.groupby(rr.index.year)}
    out["position_at_data_end"] = {s: round(float(w[s][-1]), 2) for s in SYMBOLS}
    return out, r


def sel_metrics(frames, w):
    r, _, tr, _ = run(frames, w)
    st = stats(r, tr, None, None, START, SPLIT)
    return st["sharpe"], st["max_dd_pct"], st["trades"], r


def pick_tie(cands):
    """cands: list of (key, score, max_dd); best score, then within TIE prefer shallower drawdown."""
    best = max(c[1] for c in cands)
    band = [c for c in cands if c[1] >= best - TIE]
    return max(band, key=lambda c: c[2])[0]


def dd_brake(w, r_shadow, idx, D, X):
    eq = (1 + r_shadow).cumprod()
    dd = (eq / eq.cummax() - 1).to_numpy()
    dec = np.asarray(dec_mask(idx, D))
    scale = np.ones(len(idx))
    cur = 1.0
    for i in range(len(idx)):
        if dec[i]:
            cur = 0.5 if dd[i] < -X else 1.0
        scale[i] = cur
    return {s: w[s] * scale for s in SYMBOLS}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames = load(sys.argv[2] if len(sys.argv) > 2 else None)
    idx = frames["BTC"].index
    feat = features(frames, idx)
    res = dict(schema_version="agent_crowd_timing_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
               plan="analysis/strategy_factory/ideas/agent_crowd_timing_20261013/PLAN.md")

    # Baseline P1 with the original functions, and equality check with this engine
    base_w = {s: aps.to_weights(aps.signal("P1_crowd_contrarian", frames[s], dict(L=24, k=0.5)), idx).to_numpy() for s in SYMBOLS}
    r_orig, _, _ = aps.run_weights(frames, {s: pd.Series(base_w[s], index=idx) for s in SYMBOLS})
    base_p = dict(D=24, L=24, a=0.5, b="a")
    eng_w = sides(feat, idx, base_p)
    res["baseline_engine_equal"] = bool(all(np.array_equal(eng_w[s], base_w[s]) for s in SYMBOLS))
    r_eng, _, _, _ = run(frames, eng_w)
    res["baseline_return_max_abs_diff"] = float((r_eng - r_orig).abs().max())
    res["P1_baseline"], _ = full_report(frames, base_w, idx)

    # Stage A
    grid = {}
    for ix in itertools.product(range(3), range(3), range(2), range(3)):
        p = dict(D=D_AX[ix[0]], L=L_AX[ix[1]], a=A_AX[ix[2]], b=B_AX[ix[3]])
        sd = sides(feat, idx, p)
        r, _, tr, turn = run(frames, sd)
        sel = stats(r, tr, turn, sd, START, SPLIT)
        grid[ix] = dict(p=p, sd=sd, sel=sel, test=stats(r, tr, turn, sd, SPLIT, END), last3=stats(r, tr, turn, sd, LAST3, END))
        print("A", p, sel["sharpe"], sel["max_dd_pct"], sel["trades"], flush=True)
    dims = (3, 3, 2, 3)

    def plateau(ix):
        vals = [grid[ix]["sel"]["sharpe"]]
        for k in range(4):
            for st in (-1, 1):
                nb = list(ix)
                nb[k] += st
                if 0 <= nb[k] < dims[k]:
                    vals.append(grid[tuple(nb)]["sel"]["sharpe"])
        return float(np.median(vals))
    elig = [ix for ix in grid if grid[ix]["sel"]["trades"] >= 30]
    a_pick = pick_tie([(ix, plateau(ix), grid[ix]["sel"]["max_dd_pct"]) for ix in elig])
    pA = grid[a_pick]["p"]
    sdA = grid[a_pick]["sd"]
    tests = np.array([g["test"]["total_pct"] for g in grid.values()])
    tsh = np.array([g["test"]["sharpe"] for g in grid.values()])
    res["stageA"] = dict(pick=pA, pick_plateau=round(plateau(a_pick), 2),
                         grid_test_summary=dict(median_total_pct=round(float(np.median(tests)), 1), positive_share=round(float((tests > 0).mean()), 2),
                                                median_sharpe=round(float(np.median(tsh)), 2), min_total_pct=float(tests.min()), max_total_pct=float(tests.max())),
                         grid=[dict(g["p"], plateau=round(plateau(ix), 2), **{f"sel_{k}": v for k, v in g["sel"].items()},
                                    **{f"test_{k}": g["test"][k] for k in ("total_pct", "sharpe", "max_dd_pct", "trades", "turnover_per_year")},
                                    last3m_pct=g["last3"]["total_pct"]) for ix, g in grid.items()])

    # Stage B
    stB, wB_all = {}, {}
    for sch in ("S0", "S1", "S2", "S3"):
        w, kap = apply_sizing(sdA, feat, idx, sch, pA["L"])
        sh, dd, nt, _ = sel_metrics(frames, w)
        stB[sch] = dict(kappa=kap, sel_sharpe=sh, sel_max_dd=dd)
        wB_all[sch] = w
    b_pick = pick_tie([(k, v["sel_sharpe"], v["sel_max_dd"]) for k, v in stB.items()])
    if stB["S0"]["sel_sharpe"] >= max(x["sel_sharpe"] for x in stB.values()) - TIE:
        b_pick = "S0"  # default when inside the tie band (PLAN)
    wB = wB_all[b_pick]
    res["stageB"] = dict(pick=b_pick, schemes=stB)

    # Stage C
    _, _, _, rB = sel_metrics(frames, wB)
    stC, wC_all = {}, {}
    for ov in ("R0", "R1_stop2atr", "R2_stop3atr", "R3_brake15", "R4_brake25"):
        if ov == "R0":
            w = wB
        elif ov.startswith("R1") or ov.startswith("R2"):
            k = 2.0 if ov.startswith("R1") else 3.0
            sd = sides(feat, idx, pA, k_stop=k)
            w, _ = apply_sizing(sd, feat, idx, b_pick, pA["L"], kappa=stB[b_pick]["kappa"])
        else:
            w = dd_brake(wB, rB, idx, pA["D"], 0.15 if ov.startswith("R3") else 0.25)
        sh, dd, nt, _ = sel_metrics(frames, w)
        stC[ov] = dict(sel_sharpe=sh, sel_max_dd=dd)
        wC_all[ov] = w
    c_pick = pick_tie([(k, v["sel_sharpe"], v["sel_max_dd"]) for k, v in stC.items()])
    band = [k for k, v in stC.items() if v["sel_sharpe"] >= max(x["sel_sharpe"] for x in stC.values()) - TIE]
    if "R0" in band:
        c_pick = "R0"  # default when inside the tie band (PLAN)
    res["stageC"] = dict(pick=c_pick, overlays=stC)
    wF = wC_all[c_pick]
    res["PICK"] = dict(timing=pA, sizing=b_pick, overlay=c_pick)
    res["PICK"].update(full_report(frames, wF, idx)[0])
    res["PICK_stageA_only"] = full_report(frames, sdA, idx)[0]

    # Diagnostics (not selection): one factor at a time on the P1 baseline timing
    diag = {}
    for sch in ("S1", "S2", "S3"):
        w, _ = apply_sizing({s: base_w[s] for s in SYMBOLS}, feat, idx, sch, 24)
        rep = full_report(frames, w, idx)[0]
        diag[f"P1+{sch}"] = {k: rep[k] for k in ("selection", "test_last11", "last3m")}
    _, _, _, rP = sel_metrics(frames, base_w)
    for ov in ("R1_stop2atr", "R2_stop3atr", "R3_brake15", "R4_brake25"):
        if ov.startswith("R1") or ov.startswith("R2"):
            w = sides(feat, idx, base_p, k_stop=2.0 if ov.startswith("R1") else 3.0)
        else:
            w = dd_brake(base_w, rP, idx, 24, 0.15 if ov.startswith("R3") else 0.25)
        rep = full_report(frames, w, idx)[0]
        diag[f"P1+{ov}"] = {k: rep[k] for k in ("selection", "test_last11", "last3m")}
    for sch in ("S0", "S1", "S2", "S3"):
        rep = full_report(frames, wB_all[sch], idx)[0]
        diag[f"stageA_pick+{sch}"] = {k: rep[k] for k in ("selection", "test_last11", "last3m")}
    for ov, w in wC_all.items():
        rep = full_report(frames, w, idx)[0]
        diag[f"stageAB_pick+{ov}"] = {k: rep[k] for k in ("selection", "test_last11", "last3m")}
    res["diagnostics_not_selection"] = diag

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    brief = {k: v for k, v in res.items() if k not in ("stageA", "diagnostics_not_selection")}
    brief["stageA"] = {k: v for k, v in res["stageA"].items() if k != "grid"}
    print(json.dumps(brief, indent=1, default=str))


if __name__ == "__main__":
    main()
