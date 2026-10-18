"""USDC-margined Binance perps (BTCUSDC, ETHUSDC, SOLUSDC) into an immutable snapshot, to compare with the USDT perps we trade in research.

Why: Binance runs a 0% maker fee promotion on USDC perps (fee table read 2026-10-18); funding, liquidity and price tracking must be measured
before the live executor could use them. No keys. Needs a network path to binance (the user's WARP).
Files: klines 1h + 5m (Vision monthly + daily for the current month), funding (fapi REST), bookDepth raw summaries for the last 30 days
(+/-0.2 % and +/-1 % notional per side, hourly mean) for the USDC and the USDT symbol on the same days.
Output: data/snapshots/usdc_perps_<date>/ (parquet + manifest.json). Never overwrites an existing file.
Usage: python tools/fetch_usdc_perps.py [--out DIR] [--workers 16]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from fetch_new_data2 import get

ROOT = Path(__file__).resolve().parents[1]
VISION = "https://data.binance.vision/data/futures/um"
SYMS = ("BTCUSDC", "ETHUSDC", "SOLUSDC")
START = pd.Timestamp("2022-01-01", tz="UTC")
KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count", "taker_buy_volume",
         "taker_buy_quote_volume", "ignore"]


def read_zip(b, names=None):
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        return pd.read_csv(z.open(z.namelist()[0]), header=None if names else "infer", names=names, dtype=str if names else None)


def klines(sym, tf, last, pool):
    cur = last.to_period("M").start_time.tz_localize("UTC")
    urls = [f"{VISION}/monthly/klines/{sym}/{tf}/{sym}-{tf}-{m:%Y-%m}.zip" for m in pd.date_range(START, last, freq="MS") if m < cur]
    urls += [f"{VISION}/daily/klines/{sym}/{tf}/{sym}-{tf}-{d:%Y-%m-%d}.zip" for d in pd.date_range(cur, last, freq="D")]
    bodies = list(pool.map(lambda u: get(u, ok404=True), urls))
    frames = [x[x["open_time"] != "open_time"] for x in (read_zip(b, KCOLS) for b in bodies if b)]
    f = pd.concat(frames, ignore_index=True).drop(columns="ignore").apply(pd.to_numeric)
    f.insert(0, "timestamp", pd.to_datetime(f["open_time"], unit="ms", utc=True))
    return f.drop_duplicates("timestamp").sort_values("timestamp"), dict(source=f"{VISION}/monthly|daily/klines/{sym}/{tf}/",
                                                                         missing_archives=sum(b is None for b in bodies), known_time="bar open T known at T + tf")


def funding(sym):
    rows, t = [], int(START.timestamp() * 1000)
    while True:
        x = json.loads(get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={sym}&startTime={t}&limit=1000"))
        if not x:
            break
        rows += x
        t = int(x[-1]["fundingTime"]) + 1
        if len(x) < 1000:
            break
    f = pd.DataFrame(rows)
    f.insert(0, "timestamp", pd.to_datetime(f["fundingTime"], unit="ms", utc=True))
    f["funding_rate"] = f["fundingRate"].astype(float)
    return f.drop_duplicates("timestamp"), dict(source="https://fapi.binance.com/fapi/v1/fundingRate", known_time="settled at fundingTime")


def depth(sym, last, pool, days=30):
    ds = pd.date_range(last - pd.Timedelta(days=days - 1), last, freq="D")
    bodies = list(pool.map(lambda d: get(f"{VISION}/daily/bookDepth/{sym}/{sym}-bookDepth-{d:%Y-%m-%d}.zip", ok404=True), ds))
    frames = [read_zip(b) for b in bodies if b]
    f = pd.concat(frames, ignore_index=True)
    f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True)
    f["notional"] = f["notional"].astype(float)
    f["percentage"] = f["percentage"].astype(float)
    f = f[f["percentage"].abs().isin([0.2, 1.0])]
    f["side"] = f["percentage"].map(lambda p: "bid" if p < 0 else "ask") + f["percentage"].abs().map(lambda p: f"_{p:g}")
    w = f.pivot_table(index="timestamp", columns="side", values="notional", aggfunc="last")
    h = w.groupby(w.index.floor("h")).mean().reset_index().rename(columns={"index": "timestamp"})
    return h, dict(source=f"{VISION}/daily/bookDepth/{sym}/", missing_days=sum(b is None for b in bodies), note="hourly mean notional within +/-pct")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / f"data/snapshots/usdc_perps_{dt.date.today():%Y%m%d}"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out)
    last = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)
    mf = out / "manifest.json"
    manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else dict(schema_version="usdc_perps_snapshot_v1", files={})

    def save(rel, frame, meta):
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(p, index=False)
        manifest["files"][rel] = dict(**meta, rows=len(frame), first=str(frame["timestamp"].min()), last=str(frame["timestamp"].max()),
                                      sha256=hashlib.sha256(p.read_bytes()).hexdigest(), bytes=p.stat().st_size,
                                      fetched_at=dt.datetime.now(dt.timezone.utc).isoformat())
        manifest["last_full_day"] = str(last.date())
        mf.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        print(rel, len(frame), frame["timestamp"].min(), "..", frame["timestamp"].max(), flush=True)

    jobs = []
    for s in SYMS:
        jobs += [(f"{s}_funding.parquet", lambda s=s: funding(s)), (f"{s}_1h.parquet", lambda s=s: klines(s, "1h", last, pool)),
                 (f"{s}_5m.parquet", lambda s=s: klines(s, "5m", last, pool)), (f"depth/{s}_depth_1h.parquet", lambda s=s: depth(s, last, pool))]
        u = s.replace("USDC", "USDT")
        jobs.append((f"depth/{u}_depth_1h.parquet", lambda u=u: depth(u, last, pool)))
    with ThreadPoolExecutor(a.workers) as pool:
        for rel, fn in jobs:
            if (out / rel).exists():
                print("exists, kept:", rel)
                continue
            try:
                save(rel, *fn())
            except Exception as e:
                manifest.setdefault("failed", {})[rel] = repr(e)[:300]
                out.mkdir(parents=True, exist_ok=True)
                mf.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
                print("FAILED", rel, repr(e)[:200], flush=True)


if __name__ == "__main__":
    main()
