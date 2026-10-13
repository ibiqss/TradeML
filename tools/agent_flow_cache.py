"""Agent flow 2026-10-13: build and cache causal hourly feature frames (combo_context_study.build + cvd extras +
large-trade / spot-aggtrade / ETF / book features). Every column is indexed by known time (bar open + 1h).

Usage: python tools/agent_flow_cache.py OUT_PICKLE
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import combo_context_study as cc  # noqa: E402
import cvd_oi_wf as cw  # noqa: E402

SNAP = cc.SNAP
NEW = cc.NEW


def _num(x):
    if x in (None, "-", ""):
        return np.nan
    x = str(x).replace(",", "")
    neg = x.startswith("(")
    v = float(x.strip("()"))
    return -v if neg else v


def etf_daily(name):
    rows = json.load(open(NEW / f"etf/{name}_flows_table.json"))
    out = {}
    for r in rows:
        vals = list(r.values())
        d, tot = vals[0], vals[-1]
        try:
            day = pd.Timestamp(d, tz="UTC")
        except Exception:
            continue
        if all(v in ("-", None) for v in vals[1:-1]):
            continue  # holiday / not yet reported
        out[day] = _num(tot)
    s = pd.Series(out).sort_index()
    # US flows for day D are published after the US close (some issuers late); conservatively usable from D+1 13:00 UTC
    s.index = pd.DatetimeIndex(s.index) + pd.Timedelta(hours=37)
    return s


def large_trades(sym, grid):
    p = SNAP / f"microstructure/{sym}USDT_aggtrades_1h.parquet"
    d = pd.read_parquet(p)
    parts = sorted((SNAP / f"microstructure/daily_aggtrades_1h/{sym}USDT").glob("*.parquet"))
    if parts:
        old = pd.concat([pd.read_parquet(x) for x in parts], ignore_index=True)
        d = pd.concat([old, d], ignore_index=True)
    d.index = cc._utc(d["timestamp"]) + cc.HOUR
    d = d[~d.index.duplicated(keep="last")].sort_index()
    cols = ["agg_trade_quote_volume", "agg_delta_quote_volume", "agg_large_delta_quote_50k", "agg_large_buy_quote_50k",
            "agg_large_sell_quote_50k", "agg_large_delta_quote_10k"]
    return d[cols].astype(float).reindex(grid)  # missing hours stay NaN (no carry-forward)


def main():
    out = Path(sys.argv[1])
    frames, grid = cc.build()
    etf = {"BTC": etf_daily("bitcoin"), "ETH": etf_daily("ethereum")}
    res = {}
    for s in cc.SYMBOLS:
        f = frames[s]
        a = cw.extras(f, s)
        for k in ("pcvd12_z", "pcvd24_z", "pcvd72_z", "scvd12_z", "scvd24_z", "scvd72_z", "oi24_z", "oi72_z", "r24_z", "r72_z"):
            f[k] = a[k]
        lt = large_trades(s, grid)
        for n in (24, 72):
            qv = lt["agg_trade_quote_volume"].rolling(n, min_periods=int(n * .8)).sum()
            f[f"lg50_{n}"] = lt["agg_large_delta_quote_50k"].rolling(n, min_periods=int(n * .8)).sum() / qv
            f[f"sm_{n}"] = (lt["agg_delta_quote_volume"] - lt["agg_large_delta_quote_10k"]).rolling(n, min_periods=int(n * .8)).sum() / qv
            f[f"lg50_{n}_z"] = cc.z(f[f"lg50_{n}"])
            f[f"sm_{n}_z"] = cc.z(f[f"sm_{n}"])
        f["lt_cov"] = lt["agg_trade_quote_volume"].notna().astype(float)
        e = etf.get(s if s != "SOL" else "BTC")
        es = cc.known(e, grid, max_age=pd.Timedelta(days=4))
        f["etf_1d"] = es
        ed = e.copy()
        f["etf_5d"] = cc.known(ed.rolling(5).sum(), grid, max_age=pd.Timedelta(days=4))
        f["etf_20d"] = cc.known(ed.rolling(20).sum(), grid, max_age=pd.Timedelta(days=4))
        res[s] = f
    pd.to_pickle(res, out)
    for s in cc.SYMBOLS:
        f = res[s]
        print(s, f.index[-1], f[["close", "pcvd72_z", "scvd72_z", "cb_premium_z", "lg50_72_z", "etf_5d", "stable_30d"]].dropna(how="all").iloc[-1].round(3).to_dict())


if __name__ == "__main__":
    main()
