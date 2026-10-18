"""USDC-margined vs USDT-margined Binance perps (BTC/ETH/SOL): funding, price gap, volume, depth, and CROWD's book on each.

Data: data/snapshots/usdc_perps_<date>/ (tools/fetch_usdc_perps.py) and the USDT research snapshot (refresh_20261014).
CROWD book: lab daily BASE weights x 1/3 per coin held 24h from 00:00, price + funding only (costs compared separately in
analysis/reports/real_cost_20261018), on the overlapping period of both venues.
Usage: python tools/usdc_vs_usdt.py USDC_SNAPSHOT_DIR OUT_DIR
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import crowd_stack_robust as sr  # noqa: E402

USDT = ROOT / "data/snapshots/refresh_20261014"


def hourly(path):
    k = pd.read_parquet(path, columns=["timestamp", "close", "quote_volume"])
    k.index = pd.to_datetime(k["timestamp"], utc=True) + pd.Timedelta(hours=1)  # close known at bar end
    return k[~k.index.duplicated()].sort_index()[["close", "quote_volume"]].astype(float)


def fund(path):
    f = pd.read_parquet(path)
    t = pd.to_datetime(f["timestamp"], utc=True).dt.ceil("h")
    return pd.Series(f["funding_rate"].astype(float).to_numpy(), index=t).groupby(level=0).sum()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    lab = sr.Lab()
    res = dict(schema_version="usdc_vs_usdt_v1", coins={})
    for s in ("BTC", "ETH", "SOL"):
        u, t = hourly(src / f"{s}USDC_1h.parquet"), hourly(USDT / f"historical/{s}USDT_1h.parquet")
        fu, ft = fund(src / f"{s}USDC_funding.parquet"), fund(USDT / f"futures_context/{s}USDT_funding.parquet")
        start = max(u.index[0], pd.Timestamp("2022-03-01", tz="UTC"))
        end = min(u.index[-1], t.index[-1])
        idx = pd.date_range(start.ceil("h"), end, freq="h", tz="UTC")
        U, T = u.reindex(idx), t.reindex(idx)
        gap = (U["close"] / T["close"] - 1) * 1e4
        FU, FT = fu.reindex(idx).fillna(0.0), ft.reindex(idx).fillna(0.0)
        n_years = len(idx) / 8760
        ru, rt = U["close"].pct_change(fill_method=None), T["close"].pct_change(fill_method=None)
        dret = pd.DataFrame(dict(u=ru, t=rt)).groupby(idx.floor("D")).sum()
        # CROWD base book on each venue
        w = lab.w[s].reindex(pd.date_range(idx[0].floor("D"), idx[-1], freq="D", tz="UTC")) / 3
        pos = w.reindex(idx).ffill().fillna(0.0).shift(1).fillna(0.0)
        bu = (pos * ru.fillna(0) - pos * FU).groupby(idx.floor("D")).sum()
        bt = (pos * rt.fillna(0) - pos * FT).groupby(idx.floor("D")).sum()
        dep = {}
        for venue in ("USDC", "USDT"):
            p = src / f"depth/{s}{venue}_depth_1h.parquet"
            if p.exists():
                d = pd.read_parquet(p)
                dep[venue] = {c: round(float(d[c].median()) / 1e6, 2) for c in d.columns if c != "timestamp"}
        last12 = idx >= idx[-1] - pd.Timedelta(days=365)
        row = dict(
            overlap=[str(idx[0]), str(idx[-1])],
            funding_annual_pct=dict(USDC=round(float(FU.sum() / n_years * 100), 2), USDT=round(float(FT.sum() / n_years * 100), 2),
                                    corr_8h=round(float(FU[FU != 0].corr(FT.reindex(FU[FU != 0].index))), 2)),
            price_gap_bps=dict(median=round(float(gap.median()), 2), p05=round(float(gap.quantile(0.05)), 2), p95=round(float(gap.quantile(0.95)), 2),
                               p99_abs=round(float(gap.abs().quantile(0.99)), 2), last12m_median=round(float(gap[last12].median()), 2)),
            daily_return_corr=round(float(dret["u"].corr(dret["t"])), 4),
            daily_tracking_error_bps=round(float((dret["u"] - dret["t"]).std() * 1e4), 2),
            median_daily_quote_volume_musd=dict(USDC=round(float(U["quote_volume"].groupby(idx.floor("D")).sum().median() / 1e6), 1),
                                                USDT=round(float(T["quote_volume"].groupby(idx.floor("D")).sum().median() / 1e6), 1)),
            depth_median_musd_last30d=dep,
            crowd_base_book=dict(USDC_annual_pct=round(float(bu.sum() / n_years * 100), 2), USDT_annual_pct=round(float(bt.sum() / n_years * 100), 2),
                                 daily_corr=round(float(bu.corr(bt)), 4), diff_annual_pct=round(float((bu - bt).sum() / n_years * 100), 2),
                                 funding_part_diff_annual_pct=round(float(-(pos * (FU - FT)).sum() / n_years * 100), 2)))
        res["coins"][s] = row
        print(f"\n== {s}USDC vs {s}USDT  {row['overlap'][0][:10]} .. {row['overlap'][1][:10]}", flush=True)
        for k, v in row.items():
            if k != "overlap":
                print(f"  {k}: {v}", flush=True)
    (out / "usdc_vs_usdt.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
