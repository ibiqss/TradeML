"""Cross-exchange crowd study (plan: analysis/strategy_factory/ideas/agent_crowd_xex_20261013/PLAN.md). Exploration only.

Backtest variants BASE / XA / XC / XF need an eligible source (hourly rows from <= 2022-06-01). Short sources get the
descriptive correlation check only. Execution and metrics are imported from tools/crowd_basket.py (unchanged).

Usage: python tools/agent_crowd_xex_study.py OUT_DIR --snapshot data/snapshots/crowd_xex_20261013 [--source bybit]
       (no --source: BASE only, used as a reproduction check of CROWD_MA200)
"""
from __future__ import annotations

import argparse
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

SEL0 = pd.Timestamp("2022-03-01", tz="UTC")
SPLIT, END, L3 = cb.SPLIT, cb.END, cb.L3
ELIGIBLE_FIRST = pd.Timestamp("2022-06-01", tz="UTC")
HOUR = pd.Timedelta(hours=1)


def ratio_series(snapshot, source, coin, grid):
    d = pd.read_parquet(snapshot / source / f"{coin}USDT_account_ratio.parquet")
    period = pd.Timedelta(days=1) if source.endswith("1D") else HOUR
    s = pd.Series(d["ratio"].astype(float).to_numpy(), index=pd.DatetimeIndex(d["timestamp"]) + period).dropna()
    s = s[s > 0]
    return cc.known(s, grid), s.index.min() - period


def binance_ratio(coin, grid):
    m = cc.read(cc.SNAP / f"futures_context/{coin}USDT_metrics_5m.parquet", ["count_long_short_ratio"], time_col="create_time",
                shift=pd.Timedelta(minutes=5))
    return cc.known(m["count_long_short_ratio"].dropna(), grid)


def rule(z24, f):
    c = f["close"]
    side = np.where(z24 > .5, -1.0, np.where(z24 < -.5, 1.0, 0.0))
    side[np.isnan(z24)] = 0.0
    daily = c[c.index.hour == 0]
    reg = np.sign(daily - daily.rolling(200, min_periods=60).mean()).reindex(f.index).ffill().to_numpy()
    return side * np.where(side * reg > 0, 1.0, 0.5)


def trades_in(frames, fn, lo, hi):
    n = 0
    for s in cc.SYMBOLS:
        f = frames[s]
        w = np.sign(pd.Series(fn(f), index=f.index)[f.index.hour == 0])
        start = (w != 0) & (w != w.shift(1))
        n += int(start[(start.index >= lo) & (start.index < hi)].sum())
    return n


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--snapshot", default="data/snapshots/crowd_xex_20261013")
    ap.add_argument("--source", default=None)
    ap.add_argument("--diag", default="gate", help="comma list of short sources for the descriptive correlation check")
    args = ap.parse_args()
    snap = (ROOT / args.snapshot).resolve()
    frames, grid = cc.build()
    res = dict(schema_version="crowd_xex_study_v1", status="EXPLORATION_ONLY_NOT_EVIDENCE",
               plan="analysis/strategy_factory/ideas/agent_crowd_xex_20261013/PLAN.md", snapshot=str(snap.relative_to(ROOT)) if snap.is_relative_to(ROOT) else str(snap))

    # descriptive check on short sources
    diag = {}
    for src in [x for x in args.diag.split(",") if x]:
        for s in cc.SYMBOLS:
            x, first = ratio_series(snap, src, s, grid)
            b = binance_ratio(s, grid)
            both = pd.concat([b, x], axis=1, keys=["bn", "x"]).dropna()
            ch = np.log(both).diff(24).dropna()
            diag[f"{src}/{s}"] = dict(overlap_hours=len(both), first=str(both.index.min()), last=str(both.index.max()),
                                      corr_level=round(float(both.corr().iloc[0, 1]), 3), corr_chg24=round(float(ch.corr().iloc[0, 1]), 3),
                                      corr_dev_from_30d_mean=round(float((both - both.rolling(720, min_periods=240).mean()).dropna().corr().iloc[0, 1]), 3))
    res["descriptive_short_sources"] = diag

    variants = {"BASE": lambda f: rule(f["global_ls_z"].rolling(24, min_periods=12).mean().to_numpy(), f)}
    if args.source:
        first_seen = []
        for s in cc.SYMBOLS:
            x, first = ratio_series(snap, args.source, s, grid)
            first_seen.append(first)
            frames[s]["x_z"] = cc.z(x)
        if max(first_seen) > ELIGIBLE_FIRST:
            res["backtest"] = f"INSUFFICIENT_HISTORY: {args.source} starts {max(first_seen)}"
        else:
            def x24(f):
                return f["x_z"].rolling(24, min_periods=12).mean()

            def xc(f):
                return rule(f[["global_ls_z", "x_z"]].mean(axis=1).rolling(24, min_periods=12).mean().to_numpy(), f)

            def xf(f):
                bn, xx = f["global_ls_z"].rolling(24, min_periods=12).mean(), x24(f)
                agree = ((bn > .5) & (xx > .5)) | ((bn < -.5) & (xx < -.5))
                return rule(bn.where(agree, 0.0).to_numpy(), f)

            variants.update(XA=lambda f: rule(x24(f).to_numpy(), f), XC=xc, XF=xf)
    books = {k: cb.daily_book(frames, fn) for k, fn in variants.items()}
    out = {}
    for k, d in books.items():
        d = d[(d.index >= SEL0) & (d.index < END)]
        out[k] = {p: dict(**cb.metrics(d, lo, hi), trades=trades_in(frames, variants[k], lo, hi))
                  for p, (lo, hi) in dict(selection=(SEL0, SPLIT), test=(SPLIT, END), last3m=(L3, END)).items()}
    res["variants"] = out
    if len(books) > 1:
        dd = pd.DataFrame(books)
        dd = dd[(dd.index >= SEL0) & (dd.index < END)]
        res["corr_daily_vs_BASE"] = {p: dd[(dd.index >= lo) & (dd.index < hi)].corr()["BASE"].round(2).to_dict()
                                     for p, (lo, hi) in dict(selection=(SEL0, SPLIT), test=(SPLIT, END)).items()}
        bsel = []
        for s in cc.SYMBOLS:
            f = frames[s]
            a = np.sign(variants["BASE"](f))[f.index.hour == 0]
            b = np.sign(variants["XA"](f))[f.index.hour == 0]
            idx = f.index[f.index.hour == 0]
            m = (idx >= SEL0) & (idx < END) & ((a != 0) | (b != 0))
            bsel.append(pd.DataFrame(dict(a=a[m], b=b[m])))
        ab = pd.concat(bsel)
        res["side_agreement_share_when_either_trades"] = round(float((ab["a"] == ab["b"]).mean()), 3)
        base = out["BASE"]["selection"]
        passing = {k: v["selection"]["sharpe"] for k, v in out.items() if k != "BASE"
                   and v["selection"]["sharpe"] >= base["sharpe"] + 0.10 and v["selection"]["max_dd_pct"] >= base["max_dd_pct"]}
        res["named_variant"] = max(passing, key=passing.get) if passing else None
        res["xa_not_binance_specific"] = bool(out["XA"]["selection"]["total_pct"] > 0 and out["XA"]["selection"]["sharpe"] >= 0.7)
    o = Path(args.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "crowd_xex_study.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
