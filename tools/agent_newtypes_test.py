"""New data types test: FLOW (Coin Metrics exchange netflow), SKEW and PCR (sampled Deribit options), per PLAN.md.

Plan: analysis/strategy_factory/ideas/agent_newtypes_20261013/PLAN.md (written before outcomes). Exploration only.

Usage: python tools/agent_newtypes_test.py OUT_DIR
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import crowd_basket as cb  # noqa: E402
from dvol_fear import metrics, trades  # noqa: E402

SNAP = ROOT / "data/snapshots/newtypes_20261013"
SEL = (pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC"))
TEST = (pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC"))
L3 = (pd.Timestamp("2026-07-11", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC"))
BASKET_SEL = (pd.Timestamp("2023-03-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC"))
GRID = dict(k=(1.0, 1.5, 2.0), H=(1, 5), two_sided=(False, True))
SRC = dict(BTC="BTC", ETH="ETH", SOL="BTC")


def z90(x):
    return (x - x.rolling(90, min_periods=60).mean()) / x.rolling(90, min_periods=60).std()


def signals():
    """Daily bullish-oriented z per source currency, indexed by the 00:00 UTC decision time at which it is usable."""
    out = {}
    for cur in ("BTC", "ETH"):
        cm = pd.read_parquet(SNAP / f"coinmetrics/coinmetrics_{cur.lower()}_daily.parquet")
        cm.index = pd.DatetimeIndex(cm.index).tz_convert("UTC").normalize()
        net7 = ((cm["FlowInExNtv"] - cm["FlowOutExNtv"]) / cm["SplyExNtv"].shift(1)).rolling(7).sum()
        flow = -z90(net7)  # bullish when net outflows
        flow.index = flow.index + pd.Timedelta(days=2)
        op = pd.read_parquet(SNAP / f"deribit/{cur}_options_daily.parquet")
        op.index = pd.DatetimeIndex(op.index).tz_convert("UTC").normalize()
        op = op.asfreq("D")
        skew = z90(op["skew25_30d"].rolling(3, min_periods=2).mean())
        pcr = z90(np.log(op["put_amount"].rolling(3, min_periods=2).sum() / op["call_amount"].rolling(3, min_periods=2).sum()))
        skew.index, pcr.index = skew.index + pd.Timedelta(days=1), pcr.index + pd.Timedelta(days=1)
        out[cur] = dict(FLOW=flow, SKEW=skew, PCR=pcr)
    return out


def make_weight_fn(sig_by_cur, sym_of, rule, k, H, two_sided):
    def fn(f):
        s = sig_by_cur[SRC[sym_of[id(f)]]][rule]
        at = f.index.hour == 0
        x = s.reindex(f.index[at])
        bull = (x >= k).astype(float)
        bear = (x <= -k).astype(float) if two_sided else pd.Series(0.0, index=x.index)
        w = (bull.rolling(H, min_periods=1).max() - bear.rolling(H, min_periods=1).max()).clip(-1, 1)
        return w.reindex(f.index).to_numpy()
    return fn


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, _ = cc.build()
    sym_of = {id(frames[s]): s for s in cc.SYMBOLS}
    sig = signals()
    lib = pd.read_parquet(ROOT / "analysis/strategy_factory/ideas/strategy_rotation_20261013/library.parquet")
    lib.index = pd.DatetimeIndex(lib.index)
    lib.index = lib.index.tz_localize("UTC") if lib.index.tz is None else lib.index.tz_convert("UTC")
    base_legs = pd.DataFrame(dict(A=cb.daily_book(frames, cb.crowd_ma200), B=cb.daily_book(frames, cb.top_follow), C=lib["ARCH_TREND_LONG"])).fillna(0)
    base = base_legs.mean(axis=1)
    keys = list(GRID)
    res = dict(schema_version="agent_newtypes_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
               plan="analysis/strategy_factory/ideas/agent_newtypes_20261013/PLAN.md", rules={},
               basket_without=dict(sel=metrics(base, BASKET_SEL), test=metrics(base, TEST), last3m=metrics(base, L3)))
    for rule in ("FLOW", "SKEW", "PCR"):
        pts = {}
        for idx in itertools.product(*(range(len(GRID[k])) for k in keys)):
            prm = {k: GRID[k][i] for k, i in zip(keys, idx)}
            fn = make_weight_fn(sig, sym_of, rule, **prm)
            d = cb.daily_book(frames, fn)
            n, _ = trades(frames, fn, SEL)
            pts[idx] = dict(params=prm, fn=fn, d=d, sel=metrics(d, SEL), sel_trades=n, test=metrics(d, TEST), last3m=metrics(d, L3))

        def plateau(idx):
            vals = [pts[idx]["sel"]["sharpe"]]
            for j in range(len(keys)):
                for step in (-1, 1):
                    nb = list(idx)
                    nb[j] += step
                    if 0 <= nb[j] < len(GRID[keys[j]]):
                        vals.append(pts[tuple(nb)]["sel"]["sharpe"])
            return float(np.median(vals))
        eligible = [i for i, v in pts.items() if v["sel_trades"] >= 30]
        if not eligible:
            res["rules"][rule] = dict(error="no grid point with >=30 selection trades")
            continue
        chosen = max(eligible, key=plateau)
        c = pts[chosen]
        legs = base_legs.join(c["d"].rename("D"), how="left").fillna(0)
        plus = legs.mean(axis=1)
        bs = legs[(legs.index >= BASKET_SEL[0]) & (legs.index < BASKET_SEL[1])]
        corr = float(bs["D"].corr(bs[["A", "B", "C"]].mean(axis=1)))
        corr_legs = {k: round(float(bs["D"].corr(bs[k])), 2) for k in ("A", "B", "C")}
        b_sel_with, b_sel_without = metrics(plus, BASKET_SEL)["sharpe"], metrics(base, BASKET_SEL)["sharpe"]
        admit = bool(c["sel"]["sharpe"] > 0 and corr < 0.3 and b_sel_with > b_sel_without)
        nt, wt = trades(frames, c["fn"], TEST)
        ns, ws = trades(frames, c["fn"], SEL)
        res["rules"][rule] = dict(
            chosen=dict(params=c["params"], plateau_sharpe=round(plateau(chosen), 2), selection=dict(c["sel"], trades=ns, win=ws),
                        test=dict(c["test"], trades=nt, win=wt), last3m=c["last3m"]),
            grid_test=dict(positive_share=round(float(np.mean([v["test"]["total_pct"] > 0 for v in pts.values()])), 2),
                           median_total_pct=float(np.median([v["test"]["total_pct"] for v in pts.values()])),
                           sel_positive_share=round(float(np.mean([v["sel"]["sharpe"] > 0 for v in pts.values()])), 2)),
            basket=dict(corr_with_basket_selection=round(corr, 2), corr_with_legs_selection=corr_legs, admitted=admit,
                        with_D=dict(sel=metrics(plus, BASKET_SEL), test=metrics(plus, TEST), last3m=metrics(plus, L3))),
            grid=[dict(v["params"], sel=v["sel"], sel_trades=v["sel_trades"], test=v["test"], last3m=v["last3m"]) for v in pts.values()])
        for g in res["rules"][rule]["grid"]:
            print(rule, g["k"], g["H"], "2s" if g["two_sided"] else "L ", "| sel", g["sel"]["total_pct"], g["sel"]["sharpe"], g["sel_trades"],
                  "| test", g["test"]["total_pct"], g["test"]["sharpe"], g["test"]["max_dd_pct"], "| l3", g["last3m"]["total_pct"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "agent_newtypes.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({r: {k: v[k] for k in ("chosen", "grid_test", "basket") if k in v} for r, v in res["rules"].items()}, indent=1, default=str))
    print("basket_without", res["basket_without"])


if __name__ == "__main__":
    main()
