"""Daily option-flow features from the full Deribit trade history (data/snapshots/deribit_options_full_20261016), BTC and ETH.

Each trade: expiry 08:00 UTC of the instrument date, T in years, Black-Scholes delta (r = 0) from the trade's own iv and index price;
sign = +1 when the taker bought. Day D uses trades with timestamp in [D, D+1) -> known at D+1 00:00 UTC (the decision of day D+1).
Features: notional_usd, n_trades, pcr (put / call notional), flow (taker net delta USD / notional), block_share, block_flow (same, block
trades only), big_flow (non-block trades >= 250k USD notional), skew25 (median iv puts delta -0.35..-0.15 minus calls 0.15..0.35,
7-45 days), atm_iv (|delta| 0.4..0.6, 7-45 days), put_demand (taker net put notional, delta -0.35..-0.05, / notional).
Usage: python tools/deribit_daily_features.py OUT_DIR [--workers 14]
"""
from __future__ import annotations

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data/snapshots/deribit_options_full_20261016"
MON = dict(JAN=1, FEB=2, MAR=3, APR=4, MAY=5, JUN=6, JUL=7, AUG=8, SEP=9, OCT=10, NOV=11, DEC=12)
PAT = re.compile(r"^[A-Z]+-(\d{1,2})([A-Z]{3})(\d{2})-([\d.d]+)-([CP])$")


def one(path):
    f = pd.read_parquet(path, columns=["timestamp", "instrument_name", "direction", "iv", "index_price", "amount", "block_trade_id"])
    day = pd.Timestamp(path.stem, tz="UTC")
    if f.empty:
        return dict(day=day)
    p = f["instrument_name"].str.extract(PAT)
    ok = p[0].notna()
    f, p = f[ok], p[ok]
    exp = pd.to_datetime(p[0].str.zfill(2) + p[1].map(lambda m: f"{MON[m]:02d}") + "20" + p[2], format="%d%m%Y", utc=True) + pd.Timedelta(hours=8)
    K = pd.to_numeric(p[3].str.replace("d", "."), errors="coerce").to_numpy()
    call = (p[4] == "C").to_numpy()
    S = f["index_price"].to_numpy(float)
    T = ((exp - f["timestamp"]).dt.total_seconds() / (365 * 86400)).to_numpy()
    sig = f["iv"].to_numpy(float) / 100
    with np.errstate(all="ignore"):
        d1 = (np.log(S / K) + 0.5 * sig ** 2 * T) / (sig * np.sqrt(T))
        nd1 = np.where(np.isfinite(d1), ndtr(np.nan_to_num(d1)), np.nan)
    delta = np.where(call, nd1, nd1 - 1)
    days_to = T * 365
    sign = np.where(f["direction"].to_numpy() == "buy", 1.0, -1.0)
    notional = f["amount"].to_numpy(float) * S
    blk = f["block_trade_id"].notna().to_numpy()
    good = np.isfinite(delta)
    tot = notional[good].sum()
    dflow = sign * notional * delta
    out = dict(day=day, n_trades=int(len(f)), notional_usd=float(notional.sum()))
    cn, pn = notional[good & call].sum(), notional[good & ~call].sum()
    out["pcr"] = float(pn / cn) if cn > 0 else np.nan
    out["flow"] = float(np.nansum(dflow[good]) / tot) if tot > 0 else np.nan
    bt = notional[good & blk].sum()
    out["block_share"] = float(bt / tot) if tot > 0 else np.nan
    out["block_flow"] = float(np.nansum(dflow[good & blk]) / bt) if bt > 0 else 0.0
    big = good & ~blk & (notional >= 250_000)
    out["big_flow"] = float(np.nansum(dflow[big]) / notional[big].sum()) if big.any() else 0.0
    win = good & (days_to >= 7) & (days_to <= 45)
    pw = win & ~call & (delta >= -0.35) & (delta <= -0.15)
    cw = win & call & (delta >= 0.15) & (delta <= 0.35)
    out["skew25"] = float(np.median(sig[pw]) - np.median(sig[cw])) if pw.sum() >= 5 and cw.sum() >= 5 else np.nan
    aw = win & (np.abs(delta) >= 0.4) & (np.abs(delta) <= 0.6)
    out["atm_iv"] = float(np.median(sig[aw])) if aw.sum() >= 5 else np.nan
    pd_ = good & ~call & (delta >= -0.35) & (delta <= -0.05)
    out["put_demand"] = float(np.sum(sign[pd_] * notional[pd_]) / tot) if tot > 0 else np.nan
    out["delta_coverage"] = float(good.mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for cur in ("BTC", "ETH"):
        files = sorted((SNAP / cur).glob("*.parquet"))
        with ProcessPoolExecutor(a.workers) as pool:
            rows = list(pool.map(one, files, chunksize=8))
        d = pd.DataFrame(rows).set_index("day").sort_index()
        d["known_at"] = d.index + pd.Timedelta(days=1)
        d.to_parquet(out / f"{cur}_options_daily.parquet")
        print(cur, len(d), d.index.min().date(), d.index.max().date(), "| median coverage", round(float(d["delta_coverage"].median()), 3),
              "| nan share", d[["pcr", "flow", "skew25", "atm_iv"]].isna().mean().round(3).to_dict(), flush=True)
        print(d[["n_trades", "notional_usd", "pcr", "flow", "block_share", "block_flow", "big_flow", "skew25", "atm_iv", "put_demand"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
