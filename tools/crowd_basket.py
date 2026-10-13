"""Different-source basket: CROWD_MA200 + TOP_FOLLOW + TREND_LONG with weights fixed on the selection period.

Plan: analysis/strategy_factory/ideas/crowd_basket_20261013/PLAN.md (commit 6474c515). Exploration only.

Usage: python tools/crowd_basket.py OUT_DIR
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

SEL0, SPLIT, END = pd.Timestamp("2023-03-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2026-10-11", tz="UTC")
L3 = pd.Timestamp("2026-07-11", tz="UTC")
COST = 0.001


def daily_book(frames, weight_fn):
    parts = []
    for s in cc.SYMBOLS:
        f = frames[s]
        c = f["close"]
        w = pd.Series(weight_fn(f), index=f.index)
        pos = w.where(f.index.hour == 0).ffill().fillna(0.0) / 3
        held = pos.shift(1).fillna(0.0)
        parts.append(held * c.pct_change().fillna(0.0) - held.diff().abs().fillna(0.0) * COST - held * f["fund_hourly"])
    p = pd.concat(parts, axis=1).sum(axis=1)
    return p.groupby(p.index.floor("D")).sum()


def crowd_ma200(f):
    c = f["close"]
    z = f["global_ls_z"].rolling(24, min_periods=12).mean()
    side = np.where(z > .5, -1.0, np.where(z < -.5, 1.0, 0.0))
    side[z.isna().to_numpy()] = 0.0
    daily = c[c.index.hour == 0]
    reg = np.sign(daily - daily.rolling(200, min_periods=60).mean()).reindex(f.index).ffill().to_numpy()
    return side * np.where(side * reg > 0, 1.0, 0.5)


def top_follow(f):
    x = f["toptrader_z"].rolling(24, min_periods=12).mean()
    side = np.where(x > 1.5, 1.0, np.where(x < -1.5, -1.0, 0.0))
    side[x.isna().to_numpy()] = 0.0
    return side


def metrics(d, lo, hi):
    x = d[(d.index >= lo) & (d.index < hi)]
    eq = (1 + x).cumprod()
    return dict(total_pct=round(float((eq.iloc[-1] - 1) * 100), 1), sharpe=round(float(x.mean() / x.std() * math.sqrt(365)), 2),
                max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 1),
                by_year={str(y): round(float(((1 + g).prod() - 1) * 100), 1) for y, g in x.groupby(x.index.year)})


def erc(cov, iters=500):
    n = cov.shape[0]
    w = np.ones(n) / n
    for _ in range(iters):
        rc = w * (cov @ w)
        w = w * (rc.mean() / np.maximum(rc, 1e-18)) ** 0.5
        w = w / w.sum()
    return w


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, _ = cc.build()
    lib = pd.read_parquet(ROOT / "analysis/strategy_factory/ideas/strategy_rotation_20261013/library.parquet")
    lib.index = pd.DatetimeIndex(lib.index)
    lib.index = lib.index.tz_localize("UTC") if lib.index.tz is None else lib.index.tz_convert("UTC")
    legs = pd.DataFrame(dict(A=daily_book(frames, crowd_ma200), B=daily_book(frames, top_follow), C=lib["ARCH_TREND_LONG"])).fillna(0.0)
    legs = legs[(legs.index >= SEL0) & (legs.index < END)]
    sel = legs[legs.index < SPLIT]
    res = dict(schema_version="crowd_basket_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE", plan_commit="6474c515",
               correlation=dict(selection=sel.corr().round(2).to_dict(), test=legs[legs.index >= SPLIT].corr().round(2).to_dict()),
               legs={k: dict(selection=metrics(legs[k], SEL0, SPLIT), test=metrics(legs[k], SPLIT, END), last3m=metrics(legs[k], L3, END)) for k in legs},
               baskets={})
    for combo in (("A", "B", "C"), ("A", "C")):
        cols = list(combo)
        vol = sel[cols].std().to_numpy()
        weights = dict(EW=np.ones(len(cols)) / len(cols), IV=(1 / vol) / (1 / vol).sum(), ERC=erc(sel[cols].cov().to_numpy()))
        for name, w in weights.items():
            d = legs[cols] @ w
            key = f"{name}({'+'.join(cols)})"
            res["baskets"][key] = dict(weights={c: round(float(x), 3) for c, x in zip(cols, w)}, selection=metrics(d, SEL0, SPLIT),
                                       test=metrics(d, SPLIT, END), last3m=metrics(d, L3, END))
    res["primary"] = "ERC(A+B+C)"
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_basket.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("corr selection", res["correlation"]["selection"])
    print("corr test", res["correlation"]["test"])
    for k, v in res["legs"].items():
        print("leg", k, {p: (v[p]["total_pct"], v[p]["sharpe"], v[p]["max_dd_pct"]) for p in ("selection", "test", "last3m")})
    for k, v in res["baskets"].items():
        print(k, v["weights"], {p: (v[p]["total_pct"], v[p]["sharpe"], v[p]["max_dd_pct"]) for p in ("selection", "test", "last3m")}, v["test"]["by_year"])


if __name__ == "__main__":
    main()
