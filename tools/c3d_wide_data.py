"""Data for the C3D wide-universe study (plan analysis/reports/c3d_wide_20261124/PLAN_c3d_wide.md).

Yearly universe: top 20 USDT perps by the prior 90-day median perp quote volume (data/snapshots/binance_um_1d_20261122) with >= 90 days of
history and a live spot USDT pair of the same base; BTC/ETH/SOL, stablecoins and gold tokens out. Downloads Binance Vision monthly 1d klines
(spot + USD-M, with taker buy quote volume) for the union plus BTC/ETH/SOL into data/snapshots/c3d_wide_20261124 with a sha256 manifest.
Usage: py tools/c3d_wide_data.py
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import hourly_klines_download as hk  # noqa: E402

SNAP = ROOT / "data/snapshots/binance_um_1d_20261122"
OUT = ROOT / "data/snapshots/c3d_wide_20261124"
DATES = ("2022-03-01", "2023-01-01", "2024-01-01", "2025-01-01", "2026-01-01")
EXCLUDE = {"BTC", "ETH", "SOL", "USDC", "BUSD", "TUSD", "FDUSD", "USDP", "DAI", "PAXG", "XAUT"}
REF = ("BTC", "ETH", "SOL")
MONTHS = [str(p) for p in pd.period_range("2021-09", "2026-10", freq="M")]
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote", "ignore"]


def base(perp):
    """1000SHIBUSDT -> SHIB; DOGEUSDT -> DOGE."""
    return re.sub(r"^(1000000|1000|1M)", "", perp[:-4])


def parse(b):
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        raw = z.read(z.namelist()[0]).decode()
    rows = [r.split(",") for r in raw.strip().splitlines()]
    rows = [r for r in rows if r[0].strip().isdigit()]
    df = pd.DataFrame(rows, columns=COLS[: len(rows[0])]).astype(float)
    t = df["open_time"].where(df["open_time"] < 1e14, df["open_time"] / 1000)  # spot files use microseconds from 2025
    df.index = pd.to_datetime(t.astype("int64"), unit="ms", utc=True)
    return df[["open", "high", "low", "close", "quote_volume", "taker_buy_quote"]]


def spot_live(b, date):
    """Spot USDT pair traded in the month before `date` (Vision archive exists)."""
    m = str(pd.Period(pd.Timestamp(date) - pd.Timedelta(days=1), freq="M"))
    return hk.get(f"{hk.S3}/data/spot/monthly/klines/{b}USDT/1d/{b}USDT-1d-{m}.zip") is not None


def universes():
    vol = {}
    for f in SNAP.glob("*_1d.parquet"):
        k = pd.read_parquet(f)
        if not k.empty:
            vol[f.name.replace("_1d.parquet", "")] = k["quote_volume"]
    out = {}
    for d in DATES:
        t = pd.Timestamp(d, tz="UTC")
        rank = []
        for s, v in vol.items():
            w = v[(v.index >= t - pd.Timedelta(days=90)) & (v.index < t)]
            if base(s) in EXCLUDE or len(w) < 85 or v.index.min() > t - pd.Timedelta(days=90):
                continue
            rank.append((float(w.median()), s))
        picked = []
        for _, s in sorted(rank, reverse=True):
            if spot_live(base(s), d):
                picked.append(s)
            if len(picked) == 20:
                break
        out[d] = picked
    return out


def job(kind, sym):
    path = OUT / kind / f"{sym}.parquet"
    if path.exists():
        return sym, kind, "cached"
    url = "data/spot" if kind == "spot" else "data/futures/um"
    parts = []
    for m in MONTHS:
        b = hk.get(f"{hk.S3}/{url}/monthly/klines/{sym}/1d/{sym}-1d-{m}.zip")
        if b:
            parts.append(parse(b))
    if not parts:
        return sym, kind, "empty"
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return sym, kind, len(df)


def main():
    U = universes()
    union = sorted({s for v in U.values() for s in v})
    jobs = [("perp", s) for s in union + [f"{b}USDT" for b in REF]] + [("spot", f"{base(s)}USDT") for s in union] + [("spot", f"{b}USDT") for b in REF]
    with ThreadPoolExecutor(24) as ex:
        res = list(ex.map(lambda j: job(*j), jobs))
    files = {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.rglob("*.parquet"))}
    man = dict(created_utc=pd.Timestamp.now(tz="UTC").isoformat(), source=hk.S3, plan="analysis/reports/c3d_wide_20261124/PLAN_c3d_wide.md",
               universes=U, union=union, results=res, sha256=files)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1, default=str), encoding="utf-8")
    print(json.dumps(U, indent=1))
    print([r for r in res if r[2] == "empty"])


if __name__ == "__main__":
    main()
