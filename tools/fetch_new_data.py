"""Fetch the new (never used) market-information sources into an immutable snapshot (2022-01-01 .. now).

Sources (public, no keys): Deribit DVOL (BTC, ETH, hourly), Coinbase spot candles (BTC/ETH/SOL-USD,
hourly), DefiLlama stablecoin supply (USDT, USDC, all; daily), Bybit linear funding (8h) and open
interest (hourly) for BTC/ETH/SOLUSDT, Farside spot-ETF daily flows (BTC, ETH; raw HTML + parsed table).
Responses are parsed as data only. Output: data/snapshots/newdata_<date>/ with parquet files, the raw
ETF pages and manifest.json (urls, rows, ranges, sha256, fetched_at). Never overwrites an existing file.

Usage: python tools/fetch_new_data.py [--out data/snapshots/newdata_20261012]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
START = dt.datetime(2022, 1, 1, tzinfo=dt.timezone.utc)
AGENT = {"User-Agent": "TradeBOTU-research/1.0"}


def get(url, pause=0.15, retries=4):
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers=AGENT)
            with urllib.request.urlopen(request, timeout=30) as response:
                body = response.read()
            time.sleep(pause)
            return body
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def ms(t):
    return int(t.timestamp() * 1000)


def deribit_dvol(currency, now):
    rows, end = [], ms(now)
    while True:
        url = (f"https://www.deribit.com/api/v2/public/get_volatility_index_data?currency={currency}"
               f"&start_timestamp={ms(START)}&end_timestamp={end}&resolution=3600")
        result = json.loads(get(url))["result"]
        rows += result["data"]
        if not result.get("continuation") or result["continuation"] <= ms(START):
            break
        end = result["continuation"]
    frame = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close"]).drop_duplicates("ts").sort_values("ts")
    frame.insert(0, "timestamp", pd.to_datetime(frame.pop("ts"), unit="ms", utc=True))
    return frame


def coinbase(product, now):
    rows, left = [], START
    while left < now:
        right = min(left + dt.timedelta(hours=300), now)
        url = (f"https://api.exchange.coinbase.com/products/{product}/candles?granularity=3600"
               f"&start={left.strftime('%Y-%m-%dT%H:%M:%SZ')}&end={right.strftime('%Y-%m-%dT%H:%M:%SZ')}")
        rows += json.loads(get(url, pause=0.2))
        left = right
    frame = pd.DataFrame(rows, columns=["ts", "low", "high", "open", "close", "volume"]).drop_duplicates("ts").sort_values("ts")
    frame.insert(0, "timestamp", pd.to_datetime(frame.pop("ts"), unit="s", utc=True))
    return frame[frame.timestamp < pd.Timestamp(now).floor("h")]


def stablecoins(query):
    url = "https://stablecoins.llama.fi/stablecoincharts/all" + (f"?stablecoin={query}" if query else "")
    rows = json.loads(get(url))
    frame = pd.DataFrame(dict(timestamp=pd.to_datetime([int(r["date"]) for r in rows], unit="s", utc=True),
                              circulating_usd=[float((r.get("totalCirculatingUSD") or {}).get("peggedUSD", float("nan"))) for r in rows],
                              circulating_units=[float((r.get("totalCirculating") or {}).get("peggedUSD", float("nan"))) for r in rows]))
    return frame[frame.timestamp >= pd.Timestamp(START) - pd.Timedelta(days=60)], url


def bybit_paged(path, symbol, step_hours, now, extra=""):
    rows, left = [], START
    while left < now:
        right = min(left + dt.timedelta(hours=step_hours), now)
        url = (f"https://api.bybit.com/v5/market/{path}?category=linear&symbol={symbol}{extra}"
               f"&startTime={ms(left)}&endTime={ms(right)}&limit=200")
        payload = json.loads(get(url))
        if payload.get("retCode") != 0:
            raise RuntimeError(f"bybit {path} {symbol}: {payload.get('retMsg')}")
        rows += payload["result"]["list"]
        left = right
    return rows


def bybit_funding(symbol, now):
    rows = bybit_paged("funding/history", symbol, 200 * 8 - 1, now)
    frame = pd.DataFrame(dict(timestamp=pd.to_datetime([int(r["fundingRateTimestamp"]) for r in rows], unit="ms", utc=True),
                              funding_rate=[float(r["fundingRate"]) for r in rows]))
    return frame.drop_duplicates("timestamp").sort_values("timestamp")


def bybit_open_interest(symbol, now):
    rows = bybit_paged("open-interest", symbol, 199, now, extra="&intervalTime=1h")
    frame = pd.DataFrame(dict(timestamp=pd.to_datetime([int(r["timestamp"]) for r in rows], unit="ms", utc=True),
                              open_interest=[float(r["openInterest"]) for r in rows]))
    return frame.drop_duplicates("timestamp").sort_values("timestamp")


def farside(kind):
    url = f"https://farside.co.uk/{kind}-etf-flow-all-data/"
    html = get(url)
    table = None
    try:
        from io import StringIO
        tables = pd.read_html(StringIO(html.decode("utf-8", errors="replace")))
        table = max(tables, key=len)
    except Exception as exc:  # parsing is best-effort; the raw page is kept either way
        print(f"farside {kind}: table parse failed ({type(exc).__name__}: {exc}); raw page kept", flush=True)
    return html, table, url


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=f"data/snapshots/newdata_{dt.date.today().strftime('%Y%m%d')}")
    args = parser.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    manifest = dict(schema_version="new_data_snapshot_v1", fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                    window_start=START.isoformat(), window_end=now.isoformat(), files={})

    def save(relative, frame=None, raw=None, url=None):
        path = out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"snapshot file exists, refusing to overwrite: {path}")
        if frame is not None:
            frame.to_parquet(path, index=False)
        else:
            path.write_bytes(raw)
        entry = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size, source=url)
        if frame is not None and len(frame):
            entry.update(rows=int(len(frame)), first=str(frame["timestamp"].min()), last=str(frame["timestamp"].max()))
        manifest["files"][relative] = entry
        print(relative, {k: v for k, v in entry.items() if k != "sha256"}, flush=True)

    for currency in ("BTC", "ETH"):
        save(f"deribit/{currency}_dvol_1h.parquet", deribit_dvol(currency, now), url="https://www.deribit.com/api/v2/public/get_volatility_index_data")
    for product in ("BTC-USD", "ETH-USD", "SOL-USD"):
        save(f"coinbase/{product}_1h.parquet", coinbase(product, now), url="https://api.exchange.coinbase.com/products/{product}/candles")
    for label, query in (("USDT", 1), ("USDC", 2), ("ALL", None)):
        frame, url = stablecoins(query)
        save(f"stablecoins/{label}_supply_daily.parquet", frame, url=url)
    for symbol in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        save(f"bybit/{symbol}_funding.parquet", bybit_funding(symbol, now), url="https://api.bybit.com/v5/market/funding/history")
        save(f"bybit/{symbol}_open_interest_1h.parquet", bybit_open_interest(symbol, now), url="https://api.bybit.com/v5/market/open-interest")
    for kind in ("bitcoin", "ethereum"):
        html, table, url = farside(kind)
        save(f"etf/{kind}_flows_raw.html", raw=html, url=url)
        if table is not None:
            table.columns = [str(c) for c in table.columns]
            path = out / f"etf/{kind}_flows_table.json"
            if path.exists():
                raise FileExistsError(path)
            path.write_text(table.to_json(orient="records", force_ascii=False), encoding="utf-8")
            manifest["files"][f"etf/{kind}_flows_table.json"] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=int(len(table)),
                                                                    parsed_from=f"etf/{kind}_flows_raw.html")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("done", len(manifest["files"]), "files", flush=True)


if __name__ == "__main__":
    main()
