"""F1 data integrity audit (2026-10-19): every input of the production sleeves (CROWD-F1, K2C4, TREND_LONG) and of the paper legs.

Checks per series: duplicates, gaps (missing expected stamps; longest gap), zero / negative values, OHLC consistency, taker volume <= volume,
extreme moves (|1h return| > 20 %), stale runs (value unchanged for many consecutive stamps). Output: JSON + console table.
Usage: python tools/data_integrity_audit.py OUT_DIR [--snap data/snapshots/refresh_20261014]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COINS = ("BTC", "ETH", "SOL")


def _ts(d, col="timestamp"):
    t = pd.to_datetime(d[col])
    return t.dt.tz_localize("UTC") if t.dt.tz is None else t.dt.tz_convert("UTC")


def check_series(t, step, values=None, name=""):
    t = pd.Series(t).sort_values()
    dup = int(t.duplicated().sum())
    u = t.drop_duplicates()
    diffs = u.diff().dropna()
    gaps = diffs[diffs > step]
    missing = int(((gaps / step) - 1).round().sum()) if len(gaps) else 0
    out = dict(rows=int(len(t)), first=str(u.iloc[0]) if len(u) else None, last=str(u.iloc[-1]) if len(u) else None, duplicates=dup,
               gap_count=int(len(gaps)), missing_stamps=missing, longest_gap=str(gaps.max()) if len(gaps) else "0")
    if len(gaps):
        big = gaps.sort_values(ascending=False).head(3)
        out["largest_gaps_end"] = [str(u.loc[i]) for i in big.index]
    if values is not None:
        for col, v in values.items():
            v = pd.Series(np.asarray(v, float))
            out[f"{col}_nan"] = int(v.isna().sum())
            out[f"{col}_le0"] = int((v <= 0).sum())
            same = (v.diff() == 0).astype(int)
            run = same.groupby((same == 0).cumsum()).cumsum().max() if len(v) else 0
            out[f"{col}_longest_unchanged_run"] = int(run)
    return out


def klines(path, step):
    d = pd.read_parquet(path)
    t = _ts(d)
    r = check_series(t, step, {c: d[c] for c in ("open", "high", "low", "close", "volume") if c in d}, path.name)
    o, h, l, c = (d[k].astype(float) for k in ("open", "high", "low", "close"))
    r["ohlc_inconsistent"] = int(((l > o.combine(c, min) + 1e-12) | (h < o.combine(c, max) - 1e-12) | (l > h)).sum())
    if "taker_buy_volume" in d:
        r["taker_gt_volume"] = int((d["taker_buy_volume"].astype(float) > d["volume"].astype(float) * (1 + 1e-9)).sum())
    ret = c.pct_change()
    r["abs_ret_gt_20pct"] = int((ret.abs() > 0.2).sum())
    return r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    snap = ROOT / (sys.argv[sys.argv.index("--snap") + 1] if "--snap" in sys.argv else "data/snapshots/refresh_20261014")
    new = ROOT / "data/snapshots/newdata_20261014"
    usdt = ROOT / "data/snapshots/usdtusd_20261014"
    H, M5 = pd.Timedelta(hours=1), pd.Timedelta(minutes=5)
    res = {}
    for s in COINS:
        res[f"{s}/perp_1h"] = klines(snap / f"historical/{s}USDT_1h.parquet", H)
        res[f"{s}/perp_5m"] = klines(snap / f"historical/{s}USDT_5m.parquet", M5)
        res[f"{s}/spot_1h"] = klines(snap / f"spot_historical/{s}USDT_1h.parquet", H)
        cbp = new / f"coinbase/{s}-USD_1h.parquet"
        if cbp.exists():
            res[f"{s}/coinbase_1h"] = klines(cbp, H)
        m = pd.read_parquet(snap / f"futures_context/{s}USDT_metrics_5m.parquet")
        res[f"{s}/metrics_5m"] = check_series(_ts(m, "create_time"), M5, {c: m[c] for c in ("sum_open_interest", "sum_open_interest_value", "count_long_short_ratio",
                                                                                            "sum_toptrader_long_short_ratio")})
        o = pd.read_parquet(snap / f"futures_context/{s}USDT_open_interest_1h.parquet")
        res[f"{s}/open_interest_1h"] = check_series(_ts(o), H, {"sum_open_interest": o["sum_open_interest"]})
        f = pd.read_parquet(snap / f"futures_context/{s}USDT_funding.parquet")
        ft = _ts(f).dt.floor("h")
        r = check_series(ft, pd.Timedelta(hours=8), {"funding_rate": f["funding_rate"].abs() + 1e-12})
        r["funding_abs_gt_0.3pct"] = int((f["funding_rate"].astype(float).abs() > 0.003).sum())
        r["off_schedule_hours"] = int((~ft.dt.hour.isin([0, 8, 16])).sum())
        res[f"{s}/funding"] = r
    up = usdt / "coinbase/USDT-USD_1h.parquet"
    if up.exists():
        res["USDT-USD/coinbase_1h"] = klines(up, H)
    print(f"{'series':26s} {'rows':>8s} {'dup':>4s} {'gaps':>5s} {'missing':>7s} {'longest gap':>16s}  issues")
    for k, r in res.items():
        issues = {kk: v for kk, v in r.items() if (kk.endswith("_le0") or kk.endswith("_nan") or kk in ("ohlc_inconsistent", "taker_gt_volume", "abs_ret_gt_20pct",
                  "funding_abs_gt_0.3pct", "off_schedule_hours")) and v}
        runs = {kk: v for kk, v in r.items() if kk.endswith("_longest_unchanged_run") and v >= 24}
        print(f"{k:26s} {r['rows']:8d} {r['duplicates']:4d} {r['gap_count']:5d} {r['missing_stamps']:7d} {r['longest_gap']:>16s}  {issues} {runs}")
    (out / "data_integrity.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
