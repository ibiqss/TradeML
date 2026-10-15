"""CROWD_MA200 decided on a volume clock vs the daily clock, same 5m engine (BTC/ETH/SOL, equal weight, risk-matched).

Plan: analysis/strategy_factory/ideas/liq_volclock_20261015/PLAN.md part B (commit bb5344d4), written before results.
Usage: python tools/crowd_volclock.py OUT_DIR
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
import crowd_variants as cv  # noqa: E402  (refresh_20261014 paths)
import crowd_multicoin as cm  # noqa: E402
import combo_context_study as cc  # noqa: E402

SNAP = ROOT / "data/snapshots/refresh_20261014"
FIVE = pd.Timedelta(minutes=5)
START = pd.Timestamp("2022-01-01", tz="UTC")
SEL, TEST, L3W = cv.SEL, cv.TEST, cv.L3
COST = cv.COST


def coin_5m(s, f):
    p = pd.read_parquet(SNAP / f"historical/{s}USDT_5m.parquet", columns=["timestamp", "close", "quote_volume"])
    p.index = cc._utc(p["timestamp"]) + FIVE  # bar close time
    p = p[~p.index.duplicated(keep="last")].sort_index()
    p = p[(p.index > START) & (p.index <= cc.END)]
    fr = pd.read_parquet(SNAP / f"futures_context/{s}USDT_funding.parquet", columns=["timestamp", "funding_rate"])
    fund = pd.Series(fr["funding_rate"].astype(float).to_numpy(), index=cc._utc(fr["timestamp"]).dt.ceil("5min")).groupby(level=0).sum()
    z24 = f["global_ls_z"].rolling(24, min_periods=12).mean()
    reg = pd.Series(cv.regime(f), index=f.index)
    d = pd.DataFrame(index=p.index)
    d["close"], d["qv"] = p["close"].astype(float), p["quote_volume"].astype(float)
    d["fund"] = fund.reindex(d.index).fillna(0.0)
    d["z24"] = z24.reindex(d.index, method="ffill", limit=12)
    d["reg"] = reg.reindex(d.index, method="ffill", limit=12)
    side = np.where(d["z24"] > .5, -1.0, np.where(d["z24"] < -.5, 1.0, 0.0))
    side[d["z24"].isna().to_numpy()] = 0.0
    d["w"] = side * np.where(side * d["reg"].fillna(0).to_numpy() > 0, 1.0, 0.5)
    return d


def decision_mask(d, clock, k=1):
    t = d.index
    if clock == "daily":
        return (t.hour == 0) & (t.minute == 0)
    day = t.floor("D")
    dv = d["qv"].groupby(day).sum()
    thr = (dv.shift(1).rolling(90, min_periods=30).median() / k).reindex(day).to_numpy()
    qv = d["qv"].to_numpy()
    mask = np.zeros(len(d), dtype=bool)
    acc = 0.0
    for i in range(len(d)):
        acc += qv[i]
        if np.isfinite(thr[i]) and acc >= thr[i]:
            mask[i] = True
            acc = 0.0
    return mask


def book(d, mask):
    pos = pd.Series(np.where(mask, d["w"].to_numpy() / 3, np.nan), index=d.index).ffill().fillna(0.0)
    held = pos.shift(1).fillna(0.0)
    r = held * d["close"].pct_change().fillna(0.0) - held * d["fund"] - pos.diff().abs().fillna(pos.abs()) * COST
    g = held.abs()
    return pd.DataFrame(dict(net=r.groupby(r.index.floor("D")).sum(), gross=g.groupby(g.index.floor("D")).mean())), int(mask.sum())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    frames, _ = cc.build()
    data = {s: coin_5m(s, frames[s]) for s in cc.SYMBOLS}
    res = dict(schema_version="crowd_volclock_v1", plan_commit="bb5344d4", status="DESCRIPTIVE_PREVIOUSLY_INSPECTED_HISTORY", configs={})
    base_vol = None
    check = cv.book(frames, cv.variants()["BASE"])["net"]
    for name, clock, k in (("DAILY", "daily", 1), ("VOL_k1", "volume", 1), ("VOL_k2", "volume", 2)):
        parts, n_dec = [], {}
        for s, d in data.items():
            b, n = book(d, decision_mask(d, clock, k))
            parts.append(b)
            n_dec[s] = n
        port = pd.DataFrame(dict(net=pd.concat([p["net"] for p in parts], axis=1).fillna(0).sum(axis=1),
                                 gross=pd.concat([p["gross"] for p in parts], axis=1).fillna(0).sum(axis=1)))
        sel = port[(port.index >= SEL[0]) & (port.index < SEL[1])]["net"]
        if base_vol is None:
            base_vol = sel.std()
            res["daily_5m_vs_hourly_engine_corr"] = round(float(port["net"].corr(check.reindex(port.index))), 4)
        scale = float(base_vol / sel.std())
        pm = port.copy()
        pm["net"], pm["gross"] = port["net"] * scale, port["gross"] * scale
        r = {p: cm.metrics(pm, *w) for p, w in (("selection", SEL), ("test", TEST), ("last3m", L3W))}
        yrs = (port.index.max() - port.index.min()).days / 365
        res["configs"][name] = dict(scale=round(scale, 3), decisions_per_day=round(sum(n_dec.values()) / 3 / (yrs * 365), 2), risk_matched=r)
        print(f"{name:7s} dec/day {res['configs'][name]['decisions_per_day']} scale {scale:4.2f} | SEL cagr {r['selection']['cagr_pct']} sh {r['selection']['sharpe']} "
              f"dd {r['selection']['max_dd_pct']} cal {r['selection']['calmar']} | TEST {r['test']['total_pct']}% sh {r['test']['sharpe']} dd {r['test']['max_dd_pct']} "
              f"-b5 {r['test']['without_best5_pct']} | L3 {r['last3m']['total_pct']}", flush=True)
    b = res["configs"]["DAILY"]["risk_matched"]
    for name in ("VOL_k1", "VOL_k2"):
        r = res["configs"][name]["risk_matched"]
        res["configs"][name]["works_vs_daily"] = bool((r["selection"]["calmar"] or -9) > (b["selection"]["calmar"] or 9)
                                                     and r["selection"]["sharpe"] > b["selection"]["sharpe"] and r["test"]["sharpe"] >= b["test"]["sharpe"] - 0.1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crowd_volclock.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("engine corr", res["daily_5m_vs_hourly_engine_corr"], "| works", {k: v.get("works_vs_daily") for k, v in res["configs"].items()})


if __name__ == "__main__":
    main()
