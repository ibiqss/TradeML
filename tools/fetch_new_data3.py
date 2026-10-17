"""Fetch net Fed liquidity inputs (FRED), Bitfinex margin long/short position sizes and the Korean premium inputs (Upbit KRW candles +
FRED KRW/USD) into an immutable snapshot. Public, no keys; responses parsed as data only.

FRED (CSV, from 2021-06): WALCL (Fed balance sheet, weekly Wed, H.4.1 Thu 16:30 ET -> known D+2), WTREGEN (TGA, same release, D+2),
RRPONTSYD (overnight reverse repo, daily, ~13:15 ET -> D+1), DEXKOUS (KRW per USD, H.10 published weekly -> known D+7, conservative).
Bitfinex: stats1 pos.size:1h:t{BTC,ETH,SOL}USD:{long,short}/hist (hourly points, as-of at each hour boundary).
Upbit: KRW-BTC / KRW-ETH / KRW-SOL 60-minute candles (close = trade_price), keyed by candle open time UTC.
Output data/snapshots/newdata3_<date>/ with parquet + manifest.json (urls, rows, ranges, sha256, known-time).
Usage: python tools/fetch_new_data3.py [--out DIR]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AGENT = {"User-Agent": "TradeBOTU-research/1.0"}
START = pd.Timestamp("2022-01-01", tz="UTC")
FRED = dict(WALCL=2, WTREGEN=2, RRPONTSYD=1, DEXKOUS=7)
H = 3_600_000


def get(url, retries=8):
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if i == retries - 1:
                raise
            time.sleep(min(60, (2 ** i) * (5 if e.code == 429 else 1)))
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(min(60, 2 ** i))


def bitfinex(sym, side, end_ms):
    key = f"pos.size:1h:t{sym}USD:{side}"  # hourly points (the 1m key needs ~250 requests per series and hits HTTP 429)
    rows, t = [], int(START.timestamp() * 1000)
    while t < end_ms:
        x = json.loads(get(f"https://api-pub.bitfinex.com/v2/stats1/{key}/hist?limit=10000&start={t}&end={end_ms}&sort=1"))
        if not x:
            break
        rows += x
        nt = int(x[-1][0]) + H
        if nt <= t:
            break
        t = nt
        time.sleep(1.2)  # Bitfinex stats rate limit (parallel requests got HTTP 429)
    f = pd.DataFrame(rows, columns=["ms", "value"]).drop_duplicates("ms").sort_values("ms")
    f["hour"] = -(-f["ms"] // H) * H  # the hour boundary this minute serves (as-of at the boundary)
    f = f.groupby("hour").last().reset_index()
    f["timestamp"] = pd.to_datetime(f["hour"], unit="ms", utc=True)
    f["known_at"] = f["timestamp"]
    return f[["timestamp", "known_at", "value"]], dict(source=f"https://api-pub.bitfinex.com/v2/stats1/{key}/hist", thinning="last minute <= each hour boundary")


def upbit(market):
    rows, to = [], pd.Timestamp.now(tz="UTC").floor("h")
    while to > START:
        x = json.loads(get(f"https://api.upbit.com/v1/candles/minutes/60?market={market}&to={to.strftime('%Y-%m-%dT%H:%M:%SZ')}&count=200"))
        if not x:
            break
        rows += x
        to = pd.Timestamp(x[-1]["candle_date_time_utc"], tz="UTC")
        time.sleep(0.15)
    f = pd.DataFrame(rows)
    f["timestamp"] = pd.to_datetime(f["candle_date_time_utc"], utc=True)
    f = f.drop_duplicates("timestamp").sort_values("timestamp")
    f = f[f["timestamp"] >= START]
    f["known_at"] = f["timestamp"] + pd.Timedelta(hours=1)
    return f[["timestamp", "known_at", "trade_price", "candle_acc_trade_price"]].rename(columns={"trade_price": "close_krw", "candle_acc_trade_price": "quote_krw"}), \
        dict(source=f"https://api.upbit.com/v1/candles/minutes/60?market={market}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / f"data/snapshots/newdata3_{dt.date.today():%Y%m%d}"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = dict(schema_version="newdata3_snapshot_v1", fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(), files={}, failed={})
    end_ms = int(pd.Timestamp.now(tz="UTC").floor("D").timestamp() * 1000)
    jobs = {}
    for sid, lag in FRED.items():
        def fred(sid=sid, lag=lag):
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2021-06-01"
            f = pd.read_csv(io.BytesIO(get(url)))
            f.columns = ["date", "value"]
            f["value"] = pd.to_numeric(f["value"], errors="coerce")
            f["timestamp"] = pd.to_datetime(f["date"], utc=True)
            f["known_at"] = f["timestamp"] + pd.Timedelta(days=lag)
            return f.dropna()[["timestamp", "known_at", "value"]], dict(source=url, known_lag_days=lag)
        jobs[f"fred/{sid}.parquet"] = fred
    for sym in ("BTC", "ETH", "SOL"):
        for side in ("long", "short"):
            jobs[f"bitfinex/{sym}_{side}_1h.parquet"] = lambda sym=sym, side=side: bitfinex(sym, side, end_ms)
        jobs[f"upbit/KRW-{sym}_1h.parquet"] = lambda sym=sym: upbit(f"KRW-{sym}")

    def run(item):
        rel, fn = item
        p = out / rel
        if p.exists():
            return rel, "exists", None
        try:
            f, meta = fn()
            p.parent.mkdir(parents=True, exist_ok=True)
            f.to_parquet(p, index=False)
            return rel, "ok", dict(**meta, rows=len(f), first=str(f["timestamp"].min()), last=str(f["timestamp"].max()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        except Exception as e:
            return rel, "failed", repr(e)[:300]

    with ThreadPoolExecutor(1) as pool:  # sequential: Bitfinex rate-limits parallel stats requests
        for rel, status, info in pool.map(run, jobs.items()):
            if status == "ok":
                man["files"][rel] = info
            elif status == "failed":
                man["failed"][rel] = info
            print(rel, status, info if status != "ok" else (info["rows"], info["first"][:10], info["last"][:10]), flush=True)
    old = out / "manifest.json"
    if old.exists():  # keep entries of files fetched by an earlier run
        prev = json.loads(old.read_text(encoding="utf-8"))
        man["files"] = {**prev.get("files", {}), **man["files"]}
        man["failed"] = {k: v for k, v in man["failed"].items() if k not in man["files"]}
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
