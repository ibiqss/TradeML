"""Fetch never-used public sources into an immutable snapshot (2022-01-01 .. last full day). No keys; responses parsed as data only.

Sources:
  binance_cm/   COIN-M perpetuals BTCUSD_PERP, ETHUSD_PERP, SOLUSD_PERP: 5m metrics (OI, account / top-trader ratios, taker ratio; Vision
                daily zips, known at create_time + 5 min), 1h klines (Vision monthly + daily for the current month), funding (dapi REST).
  cftc/         CFTC Traders in Financial Futures (futures only, dataset gpe5-46if) for CME Bitcoin, Micro Bitcoin, Ether, Micro Ether.
                Positions as of Tuesday, published Friday 15:30 ET -> usable from the following Saturday 00:00 UTC.
  hyperliquid/  hourly funding + premium for BTC, ETH, SOL (from venue start 2023-05).
  onchain/      blockchain.info daily charts (hash rate, transactions, fees, mempool, unique addresses, est. tx volume), day D usable D+1.
Output: data/snapshots/newdata2_<date>/ (parquet + manifest.json with urls, rows, ranges, sha256). Never overwrites an existing file.
Usage: python tools/fetch_new_data2.py [--out DIR] [--workers 16]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
START = pd.Timestamp("2022-01-01", tz="UTC")
AGENT = {"User-Agent": "TradeBOTU-research/1.0", "Content-Type": "application/json"}
VISION = "https://data.binance.vision/data/futures/cm"
CM = ("BTCUSD_PERP", "ETHUSD_PERP", "SOLUSD_PERP")


def get(url, data=None, pause=0.05, retries=5, ok404=False):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=AGENT)
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read()
            time.sleep(pause)
            return body
        except urllib.error.HTTPError as e:
            if e.code == 404 and ok404:
                return None
            if attempt == retries - 1:
                raise
        except Exception:
            if attempt == retries - 1:
                raise
        time.sleep(2 * (attempt + 1))


def unzip_csv(body):
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        return pd.read_csv(z.open(z.namelist()[0]))


def cm_metrics(sym, last, pool):
    days = pd.date_range(START, last, freq="D")
    urls = [f"{VISION}/daily/metrics/{sym}/{sym}-metrics-{d:%Y-%m-%d}.zip" for d in days]
    bodies = list(pool.map(lambda u: get(u, ok404=True), urls))
    frames = [unzip_csv(b) for b in bodies if b]
    f = pd.concat(frames, ignore_index=True)
    f["create_time"] = pd.to_datetime(f["create_time"], utc=True)
    f = f.drop_duplicates("create_time").sort_values("create_time")
    return f, dict(source=f"{VISION}/daily/metrics/{sym}/", missing_days=sum(b is None for b in bodies),
                   known_time="create_time + 5 min (same convention as USD-M metrics)")


def cm_klines(sym, last, pool):
    months = pd.date_range(START, last, freq="MS")
    cur = last.to_period("M").start_time.tz_localize("UTC")
    urls = [f"{VISION}/monthly/klines/{sym}/1h/{sym}-1h-{m:%Y-%m}.zip" for m in months if m < cur]
    urls += [f"{VISION}/daily/klines/{sym}/1h/{sym}-1h-{d:%Y-%m-%d}.zip" for d in pd.date_range(cur, last, freq="D")]
    bodies = list(pool.map(lambda u: get(u, ok404=True), urls))
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "base_volume", "count", "taker_buy_volume",
            "taker_buy_base_volume", "ignore"]
    frames = []
    for b in bodies:
        if b:
            with zipfile.ZipFile(io.BytesIO(b)) as z:
                x = pd.read_csv(z.open(z.namelist()[0]), header=None, names=cols, dtype=str)
            frames.append(x[x["open_time"] != "open_time"])  # newer archives carry a header row
    f = pd.concat(frames, ignore_index=True).drop(columns="ignore")
    f = f.apply(pd.to_numeric)
    f.insert(0, "timestamp", pd.to_datetime(f["open_time"], unit="ms", utc=True))
    f = f.drop_duplicates("timestamp").sort_values("timestamp")
    return f, dict(source=f"{VISION}/monthly|daily/klines/{sym}/1h/", missing_archives=sum(b is None for b in bodies),
                   known_time="bar opened at T known at T+1h; volume in contracts, base_volume in coin")


def cm_funding(sym, last):
    rows, t = [], int(START.timestamp() * 1000)
    while True:
        x = json.loads(get(f"https://dapi.binance.com/dapi/v1/fundingRate?symbol={sym}&startTime={t}&limit=1000"))
        if not x:
            break
        rows += x
        t = int(x[-1]["fundingTime"]) + 1
        if len(x) < 1000:
            break
    f = pd.DataFrame(rows)
    f.insert(0, "timestamp", pd.to_datetime(f["fundingTime"], unit="ms", utc=True))
    return f.drop_duplicates("timestamp"), dict(source="https://dapi.binance.com/dapi/v1/fundingRate", known_time="settled at fundingTime")


CFTC_MARKETS = ("BITCOIN - CHICAGO MERCANTILE EXCHANGE", "MICRO BITCOIN - CHICAGO MERCANTILE EXCHANGE",
                "ETHER CASH SETTLED - CHICAGO MERCANTILE EXCHANGE", "MICRO ETHER  - CHICAGO MERCANTILE EXCHANGE",
                "ETHER - CHICAGO MERCANTILE EXCHANGE")


def cftc():
    names = ",".join("'" + n.replace("'", "''") + "'" for n in CFTC_MARKETS)
    where = f"market_and_exchange_names in({names}) and report_date_as_yyyy_mm_dd >= '2021-10-01'"
    url = "https://publicreporting.cftc.gov/resource/gpe5-46if.json?" + urllib.parse.urlencode({"$where": where, "$limit": 50000})
    f = pd.DataFrame(json.loads(get(url)))
    f["report_date"] = pd.to_datetime(f["report_date_as_yyyy_mm_dd"], utc=True)
    f["known_at"] = f["report_date"] + pd.Timedelta(days=4)  # Tuesday positions -> Saturday 00:00 UTC (published Friday 15:30 ET)
    return f.sort_values(["market_and_exchange_names", "report_date"]), dict(
        source="https://publicreporting.cftc.gov/resource/gpe5-46if.json", markets_found=sorted(f["market_and_exchange_names"].unique()),
        known_time="known_at = report_date (Tuesday) + 4 days (Saturday 00:00 UTC); holiday delays not modelled")


def hyperliquid(coin):
    rows, t = [], int(START.timestamp() * 1000)
    while True:
        x = json.loads(get("https://api.hyperliquid.xyz/info", data=json.dumps(dict(type="fundingHistory", coin=coin, startTime=t)).encode()))
        if not x:
            break
        rows += x
        nt = int(x[-1]["time"]) + 1
        if nt <= t or len(x) < 2:
            break
        t = nt
    f = pd.DataFrame(rows)
    f.insert(0, "timestamp", pd.to_datetime(f["time"], unit="ms", utc=True))
    return f.drop_duplicates("timestamp"), dict(source="https://api.hyperliquid.xyz/info fundingHistory", known_time="settled hourly at time")


CHARTS = ("hash-rate", "n-transactions", "transaction-fees-usd", "mempool-size", "n-unique-addresses", "estimated-transaction-volume-usd",
          "miners-revenue", "difficulty")


def onchain(chart):
    x = json.loads(get(f"https://api.blockchain.info/charts/{chart}?timespan=6years&format=json&sampled=false"))
    f = pd.DataFrame(x["values"])
    f.insert(0, "timestamp", pd.to_datetime(f.pop("x"), unit="s", utc=True))
    f = f.rename(columns={"y": chart.replace("-", "_")})
    return f[f["timestamp"] >= START - pd.Timedelta(days=90)], dict(source=f"https://api.blockchain.info/charts/{chart}",
                                                                      unit=x.get("unit"), known_time="day D usable at D+1 00:00 UTC")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / f"data/snapshots/newdata2_{dt.date.today():%Y%m%d}"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out)
    last = (pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1))
    mf = out / "manifest.json"
    manifest = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else dict(schema_version="newdata2_snapshot_v1", files={})

    def save(rel, frame, meta):
        p = out / rel
        if p.exists():
            print("exists, kept:", rel)
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(p, index=False)
        ts = frame["timestamp"] if "timestamp" in frame else frame.get("create_time", frame.get("report_date"))
        manifest["files"][rel] = dict(**meta, rows=len(frame), first=str(ts.min()), last=str(ts.max()),
                                      sha256=hashlib.sha256(p.read_bytes()).hexdigest(), bytes=p.stat().st_size,
                                      fetched_at=dt.datetime.now(dt.timezone.utc).isoformat())
        manifest["last_full_day"] = str(last.date())
        mf.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        print(rel, len(frame), flush=True)

    jobs = []
    for s in CM:
        jobs += [(f"binance_cm/{s}_metrics_5m.parquet", lambda s=s, p=None: cm_metrics(s, last, pool)),
                 (f"binance_cm/{s}_klines_1h.parquet", lambda s=s: cm_klines(s, last, pool)),
                 (f"binance_cm/{s}_funding.parquet", lambda s=s: cm_funding(s, last))]
    jobs.append(("cftc/tff_crypto_weekly.parquet", cftc))
    jobs += [(f"hyperliquid/{c}_funding_1h.parquet", lambda c=c: hyperliquid(c)) for c in ("BTC", "ETH", "SOL")]
    jobs += [(f"onchain/btc_{c.replace('-', '_')}_daily.parquet", lambda c=c: onchain(c)) for c in CHARTS]
    with ThreadPoolExecutor(a.workers) as pool:
        for rel, fn in jobs:
            if (out / rel).exists():
                print("exists, kept:", rel)
                continue
            try:
                frame, meta = fn()
                save(rel, frame, meta)
            except Exception as e:  # one failing source must not stop the others
                manifest.setdefault("failed", {})[rel] = repr(e)[:300]
                mf.parent.mkdir(parents=True, exist_ok=True)
                mf.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
                print("FAILED", rel, repr(e)[:200], flush=True)


if __name__ == "__main__":
    main()
