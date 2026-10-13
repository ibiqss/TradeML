"""Fear & Greed (alternative.me) as crowd-sentiment signal: H1 contrarian level/z, H2 agreement with CROWD_MA200, H3 F&G change.

Plan: analysis/strategy_factory/ideas/agent_fng_20261013/PLAN.md (written before any outcome). Exploration only, not evidence.

Usage: python tools/agent_fng_study.py OUT_DIR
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

SNAP = ROOT / "data/snapshots/fng_20261013"
DAY = pd.Timedelta(days=1)
SEL0 = pd.Timestamp("2022-03-01", tz="UTC")
BAS0 = pd.Timestamp("2023-03-01", tz="UTC")
SPLIT, END, L3 = cb.SPLIT, cb.END, cb.L3
PERIODS = dict(selection=(SEL0, SPLIT), test=(SPLIT, END), last3m=(L3, END))
MODES = ("SIZE_1.5", "SIZE_2", "SIZE_3", "FILTER")


def verify_snapshot():
    man = json.loads((SNAP / "manifest.json").read_text(encoding="utf-8"))
    for name, meta in man["files"].items():
        h = hashlib.sha256((SNAP / name).read_bytes()).hexdigest()
        if h != meta["sha256"]:
            raise SystemExit(f"sha256 mismatch for {name}: {h} != {meta['sha256']}")
    return {k: v["sha256"] for k, v in man["files"].items()}


def fng_decision_series():
    """x[T] = value usable at decision T 00:00 UTC = value stamped T-1 (stale limit: one missing day filled, then NaN)."""
    d = pd.read_parquet(SNAP / "fng_daily.parquet")
    v = pd.Series(d["value"].astype(float).to_numpy(), index=pd.DatetimeIndex(d["timestamp"]).tz_convert("UTC")).sort_index()
    v = v[v.index >= pd.Timestamp("2022-01-01", tz="UTC")]
    days = pd.date_range(v.index[0], END, freq="D", tz="UTC")
    filled = v.reindex(days).ffill(limit=1)
    x = filled.shift(1)  # stamped D used only from D+1 00:00
    return x


def z90(x):
    m, sd = x.rolling(90, min_periods=60).mean(), x.rolling(90, min_periods=60).std()
    return (x - m) / sd


def hold(sig, h):
    """Nonzero signal held h days; a new nonzero signal replaces/extends it. NaN = no signal."""
    s = sig.fillna(0.0).to_numpy()
    out = np.zeros(len(s))
    cur, left = 0.0, 0
    for i, val in enumerate(s):
        if val != 0:
            cur, left = val, h
        if left > 0:
            out[i] = cur
            left -= 1
        else:
            cur = 0.0
    return pd.Series(out, index=sig.index)


def at_hour0(daily, f):
    """Daily decision weights -> hourly array for crowd_basket.daily_book (only hour-0 values are read)."""
    return daily.reindex(f.index).fillna(0.0).to_numpy()


def entries(daily_w):
    w = np.sign(daily_w.fillna(0.0))
    prev = w.shift(1).fillna(0.0)
    return int(((w != 0) & (w != prev)).sum())


def metrics(d, lo, hi):
    x = d[(d.index >= lo) & (d.index < hi)]
    eq = (1 + x).cumprod()
    sd = x.std()
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 1),
                sharpe=round(float(x.mean() / sd * math.sqrt(365)), 2) if sd > 0 else 0.0,
                max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1))


def sel_sharpe(d):
    x = d[(d.index >= SEL0) & (d.index < SPLIT)]
    sd = x.std()
    return float(x.mean() / sd * math.sqrt(365)) if sd > 0 else 0.0


def sel_row(d):
    row = {f"sel_{k}": v for k, v in metrics(d, SEL0, SPLIT).items()}
    row["sel_sharpe"] = round(sel_sharpe(d), 3)
    return row


def plateau(grid, neighbours):
    for key, row in grid.items():
        ks = [key] + [n for n in neighbours(key) if n in grid]
        row["plateau"] = round(float(np.mean([grid[k]["sel_sharpe"] for k in ks])), 3)
        row["n_neigh"] = len(ks) - 1
    return max(grid, key=lambda k: grid[k]["plateau"])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    hashes = verify_snapshot()
    x = fng_decision_series()
    zx = z90(x)
    frames, _ = cc.build()
    lib = pd.read_parquet(ROOT / "analysis/strategy_factory/ideas/strategy_rotation_20261013/library.parquet")
    lib.index = pd.DatetimeIndex(lib.index)
    lib.index = lib.index.tz_localize("UTC") if lib.index.tz is None else lib.index.tz_convert("UTC")
    A = cb.daily_book(frames, cb.crowd_ma200)
    legs = pd.DataFrame(dict(A=A, B=cb.daily_book(frames, cb.top_follow), C=lib["ARCH_TREND_LONG"])).fillna(0.0)
    legs = legs[legs.index < END]
    basket = legs[["A", "B", "C"]].mean(axis=1)
    days_idx = legs.index

    def window(d, lo, hi):
        return d[(d.index >= lo) & (d.index < hi)]

    def basket_stats(d):
        d = d.reindex(days_idx).fillna(0.0)
        b_sel, b_te = window(basket, BAS0, SPLIT), window(basket, SPLIT, END)
        a_sel, a_te = window(legs["A"], SEL0, SPLIT), window(legs["A"], SPLIT, END)
        ew4 = (legs[["A", "B", "C"]].sum(axis=1) + d) / 4
        return dict(corr_basket_sel=round(float(window(d, BAS0, SPLIT).corr(b_sel)), 3),
                    corr_basket_test=round(float(window(d, SPLIT, END).corr(b_te)), 3),
                    corr_A_sel=round(float(window(d, SEL0, SPLIT).corr(a_sel)), 3),
                    corr_A_test=round(float(window(d, SPLIT, END).corr(a_te)), 3),
                    ew3_sharpe_basket_window=round(float(cb.metrics(basket, BAS0, SPLIT)["sharpe"]), 3),
                    ew4_sharpe_basket_window=round(float(window(ew4, BAS0, SPLIT).mean() / window(ew4, BAS0, SPLIT).std() * math.sqrt(365)), 3))

    def full(d, n_entries_by_period):
        return {p: dict(**metrics(d, lo, hi), entries=n_entries_by_period[p]) for p, (lo, hi) in PERIODS.items()}

    def entries_periods(daily_by_coin):
        return {p: sum(entries(window(w, lo, hi)) for w in daily_by_coin.values()) for p, (lo, hi) in PERIODS.items()}

    # ---------- standalone families (H1, H3): same side for all three coins ----------
    def run_market(sig, h):
        pos = hold(sig, h)
        d = cb.daily_book(frames, lambda f: at_hour0(pos, f))
        return d, {s: pos for s in cc.SYMBOLS}

    def contrarian_level(t):
        return pd.Series(np.where(x >= 100 - t, -1.0, np.where(x <= t, 1.0, 0.0)), index=x.index).where(x.notna())

    def contrarian_z(zz, k):
        return pd.Series(np.where(zz >= k, -1.0, np.where(zz <= -k, 1.0, 0.0)), index=zz.index).where(zz.notna())

    store = {}
    H1 = {}
    for t in (10, 15, 20, 25, 30):
        for h in (1, 3, 7):
            d, pos = run_market(contrarian_level(t), h)
            key = ("L", t, h)
            store[("H1",) + key] = (d, pos)
            H1[key] = sel_row(d)
    for k in (1.0, 1.5, 2.0):
        for h in (1, 3, 7):
            d, pos = run_market(contrarian_z(zx, k), h)
            key = ("Z", k, h)
            store[("H1",) + key] = (d, pos)
            H1[key] = sel_row(d)
    axes1 = {"L": (10, 15, 20, 25, 30), "Z": (1.0, 1.5, 2.0)}
    H_AX = (1, 3, 7)

    def neigh_h1(key):
        fam, p, h = key
        out, ps = [], axes1[fam]
        i, j = ps.index(p), H_AX.index(h)
        for di in (-1, 1):
            if 0 <= i + di < len(ps):
                out.append((fam, ps[i + di], h))
            if 0 <= j + di < len(H_AX):
                out.append((fam, p, H_AX[j + di]))
        return out
    pick1 = plateau(H1, neigh_h1)

    H3 = {}
    K3 = (1.0, 1.5, 2.0)
    for n in (3, 7):
        dz = z90(x - x.shift(n))
        for direction in ("contrarian", "momentum"):
            for k in K3:
                base = contrarian_z(dz, k)
                sig = base if direction == "contrarian" else -base
                for h in H_AX:
                    d, pos = run_market(sig, h)
                    key = (n, direction, k, h)
                    store[("H3",) + key] = (d, pos)
                    H3[key] = sel_row(d)

    def neigh_h3(key):
        n, direction, k, h = key
        out = []
        i, j = K3.index(k), H_AX.index(h)
        for di in (-1, 1):
            if 0 <= i + di < len(K3):
                out.append((n, direction, K3[i + di], h))
            if 0 <= j + di < len(H_AX):
                out.append((n, direction, k, H_AX[j + di]))
        return out
    pick3 = plateau(H3, neigh_h3)

    # ---------- H2: modification of CROWD_MA200 ----------
    a_daily = {}
    for s in cc.SYMBOLS:
        f = frames[s]
        w = pd.Series(cb.crowd_ma200(f), index=f.index)
        w = w[w.index.hour == 0]
        w.index = w.index.floor("D")
        a_daily[s] = w
    a_gross_sel = np.mean([window(a_daily[s], SEL0, SPLIT).abs().reindex(window(a_daily["BTC"], SEL0, SPLIT).index).fillna(0).to_numpy()
                           for s in cc.SYMBOLS], axis=0).mean()
    defs = [("L", t) for t in (25, 30, 35, 40, 45)] + [("Z", k) for k in (0.0, 0.5, 1.0, 1.5)]

    def greed_fear(defn):
        kind, p = defn
        if kind == "L":
            g, fr = x >= 100 - p, x <= p
        else:
            g, fr = zx >= p, zx <= -p
        return g.fillna(False), fr.fillna(False)

    H2 = {}
    a_ref = dict(sel=metrics(A, SEL0, SPLIT))
    for defn in defs:
        g, fr = greed_fear(defn)
        agree = {}
        for s in cc.SYMBOLS:
            w = a_daily[s]
            gg, ff = g.reindex(w.index).fillna(False), fr.reindex(w.index).fillna(False)
            agree[s] = ((w < 0) & gg) | ((w > 0) & ff)
        for mode in MODES:
            if mode == "FILTER":
                wd = {s: a_daily[s].where(agree[s], 0.0) for s in cc.SYMBOLS}
                scale = 1.0
            else:
                m = float(mode.split("_")[1])
                raw = {s: a_daily[s] * np.where(agree[s], m, 1.0) for s in cc.SYMBOLS}
                g_raw = np.mean([window(raw[s], SEL0, SPLIT).abs().to_numpy() for s in cc.SYMBOLS], axis=0).mean()
                scale = a_gross_sel / g_raw
                wd = {s: raw[s] * scale for s in cc.SYMBOLS}
            d = cb.daily_book(frames, lambda f, wd=wd: at_hour0(wd[{id(frames[s]): s for s in cc.SYMBOLS}[id(f)]], f))
            key = (defn[0], defn[1], mode)
            store[("H2",) + key] = (d, wd)
            mt = metrics(d, SEL0, SPLIT)
            H2[key] = dict(sel_row(d), scale=round(scale, 4))
    lv, zv = (25, 30, 35, 40, 45), (0.0, 0.5, 1.0, 1.5)

    def neigh_h2(key):
        kind, p, mode = key
        ps = lv if kind == "L" else zv
        out = []
        i, j = ps.index(p), MODES.index(mode)
        for di in (-1, 1):
            if 0 <= i + di < len(ps):
                out.append((kind, ps[i + di], mode))
            if 0 <= j + di < len(MODES):
                out.append((kind, p, MODES[j + di]))
        return out
    pick2 = plateau(H2, neigh_h2)

    # ---------- picks and verdicts ----------
    a_entries = entries_periods(a_daily)
    ref = dict(A=dict(**full(A, a_entries)), basket_window=dict(ew_abc=cb.metrics(basket, BAS0, SPLIT)))
    res = dict(schema_version="agent_fng_study_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
               plan="analysis/strategy_factory/ideas/agent_fng_20261013/PLAN.md", snapshot_sha256=hashes,
               fng_first_decision=str(x.first_valid_index()), z_first_defined=str(zx.first_valid_index()),
               a_mean_gross_selection=round(float(a_gross_sel), 4), reference=ref, picks={}, grids={})
    for name, grid, pick in (("H1", H1, pick1), ("H2", H2, pick2), ("H3", H3, pick3)):
        d, pos = store[(name,) + pick]
        rec = dict(config=list(pick), plateau=grid[pick]["plateau"], **full(d, entries_periods(pos)), **basket_stats(d))
        sel = rec["selection"]
        if name == "H2":
            a_sel = ref["A"]["selection"]
            rec["admitted"] = bool(sel["sharpe"] > a_sel["sharpe"] and sel["max_dd_pct"] > a_sel["max_dd_pct"])
            rec["criteria"] = dict(sharpe_gt_A=sel["sharpe"] > a_sel["sharpe"], dd_shallower_than_A=sel["max_dd_pct"] > a_sel["max_dd_pct"])
        else:
            c = dict(sel_sharpe_ge_0_5=sel["sharpe"] >= 0.5, corr_basket_lt_0_3=rec["corr_basket_sel"] < 0.3,
                     ew4_gt_ew3=rec["ew4_sharpe_basket_window"] > rec["ew3_sharpe_basket_window"])
            rec["criteria"], rec["admitted"] = c, bool(all(c.values()))
        res["picks"][name] = rec
        res["grids"][name] = [dict(config=list(k), **v) for k, v in grid.items()]
        print(name, "pick", pick, json.dumps({k: v for k, v in rec.items() if k != "config"}))
    # informational: number of grid configs beating thresholds on selection
    res["grid_summary"] = {n: dict(n=len(g), n_sel_sharpe_ge_0_5=sum(v["sel_sharpe"] >= 0.5 for v in g.values()),
                                   best_sel_sharpe=max(v["sel_sharpe"] for v in g.values()))
                           for n, g in (("H1", H1), ("H2", H2), ("H3", H3))}
    res["grid_summary"]["H2"]["n_beat_A_both"] = sum(v["sel_sharpe"] > ref["A"]["selection"]["sharpe"] and v["sel_max_dd_pct"] > ref["A"]["selection"]["max_dd_pct"]
                                                     for v in H2.values())
    print("A", ref["A"])
    print("summary", res["grid_summary"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
