"""Order-book depth imbalance study (H1 direction, H2 absorption, H3 CROWD_MA200 confirmation).

Plan: analysis/strategy_factory/ideas/agent_book_20261013/PLAN.md (written before any outcome). Exploration only.

Usage: python tools/agent_book_study.py OUT_DIR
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

BOOK = ROOT / "data/snapshots/refresh_20261011/orderbook_context"
SEL0, SPLIT, END, L3 = cb.SEL0, cb.SPLIT, cb.END, cb.L3
BANDS = {"1pct": "1_0", "2pct": "2_0"}


def book_features(frames):
    cov = {}
    for s in cc.SYMBOLS:
        d = pd.read_parquet(BOOK / f"{s}USDT_bookdepth_1h.parquet")
        t = pd.to_datetime(d["timestamp"])
        t = t.dt.tz_localize("UTC") if t.dt.tz is None else t.dt.tz_convert("UTC")
        d.index = t + cc.HOUR  # known after the hour closes
        d = d.sort_index()
        ok = (d["book_snapshot_count"] >= 60) & (d["book_max_gap_seconds"] <= 120)
        f = frames[s]
        grid = f.index
        cov[s] = dict(rows=int(len(d)), first=str(t.min()), last=str(t.max()), dropped_quality=int((~ok).sum()))
        d = d[ok]
        for name, key in BANDS.items():
            imb = cc.known(d[f"book_imbalance_{key}_mean"].astype(float), grid)
            imb24 = imb.rolling(24, min_periods=18).mean()
            f[f"imb24_{name}"] = imb24
            f[f"imb_z_{name}"] = cc.z(imb24)
            f[f"dimb_z_{name}"] = cc.z(imb24 - imb24.shift(24))
            cov[s][f"known_hours_{name}"] = int(imb.notna().sum())
        cov[s]["grid_hours"] = int(len(grid))
    return cov


def held(daily_sig, f, hold):
    """daily_sig: Series on hour-0 rows; returns hourly weight array (value at hour 0, used by cb.daily_book)."""
    if hold == 3:
        daily_sig = daily_sig.rolling(3, min_periods=1).mean()
    return daily_sig.reindex(f.index).to_numpy()


def at0(x, f):
    return x[f.index.hour == 0]


def h1_fn(band, k, sign, hold):
    def fn(f):
        zz = at0(f[f"imb_z_{band}"], f)
        s = pd.Series(np.where(zz > k, 1.0, np.where(zz < -k, -1.0, 0.0)), index=zz.index) * (1 if sign == "follow" else -1)
        return held(s, f, hold)
    return fn


def h2_fn(band, k, m, hold):
    def fn(f):
        r, dz = at0(f["ret_24h_z"], f), at0(f[f"dimb_z_{band}"], f)
        s = pd.Series(np.where((r <= -k) & (dz >= m), 1.0, np.where((r >= k) & (dz <= -m), -1.0, 0.0)), index=r.index)
        return held(s, f, hold)
    return fn


def h3_fn(band, t, d):
    def fn(f):
        base = cb.crowd_ma200(f)
        zz = f[f"imb_z_{band}"].to_numpy()
        side = np.sign(base)
        agree = side * zz > t
        mult = np.where(np.isnan(zz), 1.0, np.where(agree, 1.0, d))
        return base * mult
    return fn


def book(frames, fn):
    """Daily PnL (via cb.daily_book) and trade count series."""
    pnl = cb.daily_book(frames, fn)
    trades = []
    for s in cc.SYMBOLS:
        f = frames[s]
        w = pd.Series(fn(f), index=f.index)
        dpos = w[f.index.hour == 0].fillna(0.0)
        prev = dpos.shift(1).fillna(0.0)
        trades.append(((dpos != 0) & (np.sign(dpos) != np.sign(prev))).astype(int))
    tr = pd.concat(trades, axis=1).sum(axis=1)
    tr.index = tr.index.floor("D")
    return pnl, tr


def m(pnl, tr, lo, hi):
    out = cb.metrics(pnl, lo, hi)
    out.pop("by_year", None)
    out["trades"] = int(tr[(tr.index >= lo) & (tr.index < hi)].sum())
    return out


def sh(pnl, lo=SEL0, hi=SPLIT):
    x = pnl[(pnl.index >= lo) & (pnl.index < hi)]
    return float(x.mean() / x.std() * math.sqrt(365)) if x.std() > 0 else 0.0


def windows(pnl, tr):
    return dict(selection=m(pnl, tr, SEL0, SPLIT), test=m(pnl, tr, SPLIT, END), last3m=m(pnl, tr, L3, END))


def corr(a, b, lo, hi):
    x = pd.concat([a, b], axis=1).fillna(0.0)
    x = x[(x.index >= lo) & (x.index < hi)]
    return round(float(x.corr().iloc[0, 1]), 3)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    frames, _ = cc.build()
    cov = book_features(frames)
    print("coverage", json.dumps(cov), flush=True)

    lib = pd.read_parquet(ROOT / "analysis/strategy_factory/ideas/strategy_rotation_20261013/library.parquet")
    lib.index = pd.DatetimeIndex(lib.index)
    lib.index = lib.index.tz_localize("UTC") if lib.index.tz is None else lib.index.tz_convert("UTC")
    A, trA = book(frames, cb.crowd_ma200)
    B = cb.daily_book(frames, cb.top_follow)
    legs = pd.DataFrame(dict(A=A, B=B, C=lib["ARCH_TREND_LONG"])).fillna(0.0)
    legs = legs[(legs.index >= SEL0) & (legs.index < END)]
    basket = legs.mean(axis=1)
    res = dict(schema_version="agent_book_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE", plan="analysis/strategy_factory/ideas/agent_book_20261013/PLAN.md",
               coverage=cov, crowd_ma200=windows(A, trA), basket_abc=dict(selection=cb.metrics(basket, SEL0, SPLIT), test=cb.metrics(basket, SPLIT, END),
                                                                          last3m=cb.metrics(basket, L3, END)))
    for v in res["basket_abc"].values():
        v.pop("by_year", None)

    def evaluate(cells, neighbours, kind):
        grid = {}
        for key, fn in cells.items():
            pnl, tr = book(frames, fn)
            grid[key] = dict(pnl=pnl, tr=tr, sel_sharpe=sh(pnl))
        for key in grid:
            grid[key]["plateau"] = float(np.mean([grid[n]["sel_sharpe"] for n in [key] + neighbours(key)]))
        pick = max(grid, key=lambda k: grid[k]["plateau"])
        g = grid[pick]
        rep = dict(grid={"|".join(map(str, k)): dict(sel_sharpe=round(v["sel_sharpe"], 3), plateau=round(v["plateau"], 3),
                                                      test_sharpe=round(sh(v["pnl"], SPLIT, END), 3)) for k, v in grid.items()},
                   pick="|".join(map(str, pick)), pick_metrics=windows(g["pnl"], g["tr"]),
                   corr_basket=dict(selection=corr(g["pnl"], basket, SEL0, SPLIT), test=corr(g["pnl"], basket, SPLIT, END)),
                   corr_crowd=dict(selection=corr(g["pnl"], A, SEL0, SPLIT), test=corr(g["pnl"], A, SPLIT, END)))
        if kind == "leg":
            l4 = legs.assign(N=g["pnl"].reindex(legs.index).fillna(0.0)).mean(axis=1)
            b_sel, b4_sel = sh(basket), sh(l4)
            rep["basket_with_leg"] = dict(selection=cb.metrics(l4, SEL0, SPLIT), test=cb.metrics(l4, SPLIT, END), last3m=cb.metrics(l4, L3, END))
            for v in rep["basket_with_leg"].values():
                v.pop("by_year", None)
            rep["admission"] = dict(sel_sharpe_ge_0_5=bool(g["sel_sharpe"] >= 0.5), corr_lt_0_3=bool(rep["corr_basket"]["selection"] < 0.3),
                                    raises_basket=bool(b4_sel > b_sel), basket_sel_sharpe=round(b_sel, 3), basket_plus_leg_sel_sharpe=round(b4_sel, 3))
        else:
            c = res["crowd_ma200"]["selection"]
            p = rep["pick_metrics"]["selection"]
            rep["admission"] = dict(sharpe_beats=bool(p["sharpe"] > c["sharpe"]), dd_beats=bool(p["max_dd_pct"] > c["max_dd_pct"]),
                                    crowd_sel=dict(sharpe=c["sharpe"], max_dd_pct=c["max_dd_pct"]))
        rep["admitted"] = bool(all(v for k, v in rep["admission"].items() if isinstance(v, bool)))
        print(kind, rep["pick"], json.dumps(rep["pick_metrics"]), rep["corr_basket"], rep["corr_crowd"], rep["admission"], flush=True)
        return rep

    K1 = (0.5, 1.0, 1.5)
    h1 = {(b, k, sg, h): h1_fn(b, k, sg, h) for b in BANDS for k in K1 for sg in ("follow", "fade") for h in (1, 3)}
    nb1 = lambda key: [(key[0], k2, key[2], key[3]) for k2 in K1 if abs(K1.index(k2) - K1.index(key[1])) == 1]
    res["H1"] = evaluate(h1, nb1, "leg")

    K2, M2 = (1.0, 1.5), (0.5, 1.0)
    h2 = {(b, k, mm, h): h2_fn(b, k, mm, h) for b in BANDS for k in K2 for mm in M2 for h in (1, 3)}
    nb2 = lambda key: [(key[0], k2, key[2], key[3]) for k2 in K2 if k2 != key[1]] + [(key[0], key[1], m2, key[3]) for m2 in M2 if m2 != key[2]]
    res["H2"] = evaluate(h2, nb2, "leg")

    T3 = (-0.5, 0.0, 0.5)
    h3 = {(b, t, d): h3_fn(b, t, d) for b in BANDS for t in T3 for d in (0.0, 0.5)}
    nb3 = lambda key: [(key[0], t2, key[2]) for t2 in T3 if abs(T3.index(t2) - T3.index(key[1])) == 1]
    res["H3"] = evaluate(h3, nb3, "mod")

    (out / "agent_book_study.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("crowd", json.dumps(res["crowd_ma200"]), "basket", json.dumps(res["basket_abc"]))


if __name__ == "__main__":
    main()
