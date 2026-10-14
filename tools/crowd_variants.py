"""Economic comparison of CROWD_MA200 variants on one engine, risk-matched on the selection window.

Plan: analysis/strategy_factory/ideas/crowd_variants_20261015/PLAN.md (commit ec24be41), written before results.
Previously inspected history; descriptive / discovery only.
Usage: python tools/crowd_variants.py OUT_DIR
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

cc.SNAP = ROOT / "data/snapshots/refresh_20261014"
cc.NEW = ROOT / "data/snapshots/newdata_20261014"
cc.USDT_USD = ROOT / "data/snapshots/usdtusd_20261014"
cc.END = pd.Timestamp("2026-10-14 18:00", tz="UTC")
import crowd_basket as cb  # noqa: E402
import agent_crowd_xex_study as xex  # noqa: E402

BYBIT = ROOT / "data/snapshots/crowd_xex_bybit_20261013"
SEL = (pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC"))
TEST = (pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2026-10-14", tz="UTC"))
L3 = (pd.Timestamp("2026-07-14", tz="UTC"), pd.Timestamp("2026-10-14", tz="UTC"))
COST = cb.COST


def regime(f):
    c = f["close"]
    daily = c[c.index.hour == 0]
    return np.sign(daily - daily.rolling(200, min_periods=60).mean()).reindex(f.index).ffill().to_numpy()


def side_of(z24):
    s = np.where(z24 > .5, -1.0, np.where(z24 < -.5, 1.0, 0.0))
    s[np.isnan(z24)] = 0.0
    return s


def invvol(f):
    c = f["close"]
    daily = c[c.index.hour == 0]
    vol30 = daily.pct_change().rolling(30).std()
    m = np.clip(vol30.rolling(365, min_periods=120).median() / vol30, .5, 2.0)
    return m.reindex(f.index).ffill().fillna(1.0).to_numpy()


def variants():
    def z24(f):
        return f["global_ls_z"].rolling(24, min_periods=12).mean().to_numpy()

    def base(f, against=0.5):
        s, reg = side_of(z24(f)), regime(f)
        return s * np.where(s * reg > 0, 1.0, against)

    def conv(f, w):
        return w * np.clip(np.abs(np.nan_to_num(z24(f))), .5, 1.5)

    def xf(f):
        bn = f["global_ls_z"].rolling(24, min_periods=12).mean()
        by = f["bybit_z"].rolling(24, min_periods=12).mean()
        agree = ((bn > .5) & (by > .5)) | ((bn < -.5) & (by < -.5))
        s, reg = side_of(bn.where(agree, 0.0).to_numpy()), regime(f)
        return s * np.where(s * reg > 0, 1.0, 0.5)

    def xc(f):
        z = f[["global_ls_z", "bybit_z"]].mean(axis=1).rolling(24, min_periods=12).mean().to_numpy()
        s, reg = side_of(z), regime(f)
        return s * np.where(s * reg > 0, 1.0, 0.5)

    return dict(BASE=base, P1=lambda f: side_of(z24(f)), Q0=lambda f: base(f, 0.0), INVVOL=lambda f: base(f) * invvol(f),
                CONV=lambda f: conv(f, base(f)), XF=xf, XC=xc, Q0_INVVOL=lambda f: base(f, 0.0) * invvol(f),
                Q0_CONV=lambda f: conv(f, base(f, 0.0)), XF_INVVOL=lambda f: xf(f) * invvol(f))


def book(frames, fn):
    """Same arithmetic as crowd_basket.daily_book, with components."""
    price, cost, fund, gross = [], [], [], []
    for s in cc.SYMBOLS:
        f = frames[s]
        w = pd.Series(fn(f), index=f.index)
        pos = w.where(f.index.hour == 0).ffill().fillna(0.0) / 3
        held = pos.shift(1).fillna(0.0)
        price.append(held * f["close"].pct_change().fillna(0.0))
        cost.append(held.diff().abs().fillna(0.0) * COST)
        fund.append(held * f["fund_hourly"])
        gross.append(held.abs())
    agg = lambda parts: (lambda p: p.groupby(p.index.floor("D")).sum())(pd.concat(parts, axis=1).sum(axis=1))
    g = pd.concat(gross, axis=1).sum(axis=1)
    return pd.DataFrame(dict(net=agg(price) - agg(cost) - agg(fund), price=agg(price), cost=agg(cost), funding=agg(fund),
                             gross=g.groupby(g.index.floor("D")).mean()))


def metrics(d, lo, hi):
    x = d[(d.index >= lo) & (d.index < hi)]
    r = x["net"]
    eq = (1 + r).cumprod()
    yrs = len(r) / 365
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else float("nan")
    dd = float((eq / eq.cummax() - 1).min())
    drop5 = r.drop(r.nlargest(5).index)
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), cagr_pct=round(float(cagr * 100), 1),
                sharpe=round(float(r.mean() / r.std() * math.sqrt(365)), 2), max_dd_pct=round(dd * 100, 1),
                calmar=round(float(cagr / abs(dd)), 2) if dd < 0 else None,
                without_best5_pct=round(float(((1 + drop5).prod() - 1) * 100), 1),
                gross_exposure=round(float(x["gross"].mean()), 3),
                cost_pct_per_year=round(float(x["cost"].sum() / yrs * 100), 2), funding_pct_per_year=round(float(x["funding"].sum() / yrs * 100), 2),
                by_year={str(y): round(float(((1 + g).prod() - 1) * 100), 1) for y, g in r.groupby(r.index.year)})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, grid = cc.build()
    for s in cc.SYMBOLS:
        x, _ = xex.ratio_series(BYBIT, "bybit", s, grid)
        frames[s]["bybit_z"] = cc.z(x)
    check = cb.daily_book(frames, cb.crowd_ma200)
    books = {k: book(frames, fn) for k, fn in variants().items()}
    diff = float((books["BASE"]["net"] - check.reindex(books["BASE"].index)).abs().max())
    base_vol = books["BASE"]["net"][(books["BASE"].index >= SEL[0]) & (books["BASE"].index < SEL[1])].std()
    res = dict(schema_version="crowd_variants_v1", plan_commit="ec24be41", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY",
               data_through=str(cc.END), engine_check_max_abs_diff_vs_crowd_basket=diff, variants={})
    for k, d in books.items():
        sel = d[(d.index >= SEL[0]) & (d.index < SEL[1])]
        scale = float(base_vol / sel["net"].std())
        dm = d.copy()
        for col in ("net", "price", "cost", "funding", "gross"):
            dm[col] = d[col] * scale
        res["variants"][k] = dict(risk_scale=round(scale, 3),
                                  raw={p: metrics(d, *w) for p, w in (("selection", SEL), ("test", TEST), ("last3m", L3))},
                                  risk_matched={p: metrics(dm, *w) for p, w in (("selection", SEL), ("test", TEST), ("last3m", L3))})
        rm = res["variants"][k]["risk_matched"]
        print(f"{k:10s} scale {scale:4.2f} | SEL cagr {rm['selection']['cagr_pct']:5.1f} sh {rm['selection']['sharpe']:4.2f} dd {rm['selection']['max_dd_pct']:6.1f} "
              f"calmar {rm['selection']['calmar']} | TEST tot {rm['test']['total_pct']:5.1f} sh {rm['test']['sharpe']:4.2f} dd {rm['test']['max_dd_pct']:6.1f} "
              f"-best5 {rm['test']['without_best5_pct']:5.1f} | L3 {rm['last3m']['total_pct']:5.1f} | gross {rm['selection']['gross_exposure']}", flush=True)
    sel_rank = sorted(res["variants"], key=lambda k: (res["variants"][k]["risk_matched"]["selection"]["calmar"] or -9,
                                                        res["variants"][k]["risk_matched"]["selection"]["sharpe"]), reverse=True)
    best = sel_rank[0]
    b_cal = res["variants"]["BASE"]["risk_matched"]["selection"]["calmar"]
    c_cal = res["variants"][best]["risk_matched"]["selection"]["calmar"]
    res["selection_ranking_calmar"] = sel_rank
    res["selected"] = best
    res["add_to_forward"] = bool(best != "BASE" and c_cal >= 1.10 * b_cal)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_variants.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("engine check", diff, "| ranking", sel_rank, "| selected", best, "add", res["add_to_forward"])


if __name__ == "__main__":
    main()
