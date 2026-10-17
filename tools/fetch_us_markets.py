"""Fetch free US-market data (no keys, no bot-protected sources) into an immutable snapshot for an equity-market edge search.

- yahoo/: daily OHLCV + adjusted close (dividends/splits) via the public chart API for broad / sector ETFs, inverse ETFs, indices, futures
  continuations, volatility indices and the dollar / yields (from each series' start, up to 1993-01-01).
- cboe/: VIX, VIX9D, VIX3M, VIX6M, VVIX, SKEW index histories; put/call volume ratios (archive CSVs to 2019-10, daily JSON from 2019-10-07);
  VIX futures settlement history per monthly contract (2013 ->).
- cftc/: Traders in Financial Futures (futures only) for E-mini S&P 500, Micro E-mini S&P 500, Nasdaq-100 mini, VIX futures.
- finra/: margin statistics workbook. fred/: NFCI, STLFSI4, BAA10Y, T10Y2Y, DGS2, VXVCLS, VXNCLS.
Known time: US daily closes ~20:00-21:15 UTC on day D; CBOE ratios after the close of D; CFTC Tuesday positions -> Saturday; FINRA
monthly ~3 weeks after month end; FRED weekly series ~5 days. Each file's manifest entry records url, rows, range and sha256.
Usage: python tools/fetch_us_markets.py [--out DIR] [--workers 8]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) TradeBOTU-research/1.0"}
YAHOO = ["SPY", "QQQ", "IWM", "DIA", "MDY", "TLT", "IEF", "SHY", "GLD", "SLV", "HYG", "LQD", "EEM", "EFA", "VNQ", "USO",
         "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB", "XLRE", "XLC", "SMH", "XBI", "ARKK", "KRE",
         "SH", "PSQ", "SDS", "QID", "SPXU", "SQQQ", "TQQQ", "UPRO", "VXX", "UVXY", "SVXY",
         "^GSPC", "^NDX", "^RUT", "^DJI", "^VIX", "^VIX9D", "^VIX3M", "^VVIX", "^SKEW", "^MOVE", "^TNX", "^IRX", "^TYX",
         "ES=F", "NQ=F", "RTY=F", "YM=F", "ZN=F", "GC=F", "CL=F", "DX-Y.NYB", "EURUSD=X", "JPY=X", "BTC-USD"]
CBOE_IDX = ["VIX", "VIX9D", "VIX3M", "VIX6M", "VVIX", "SKEW"]
CBOE_PC = ["totalpc", "equitypc", "indexpc", "vixpc", "etppc"]
CFTC = ("E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE", "MICRO E-MINI S&P 500 INDEX - CHICAGO MERCANTILE EXCHANGE",
        "NASDAQ MINI - CHICAGO MERCANTILE EXCHANGE", "NASDAQ-100 STOCK INDEX (MINI) - CHICAGO MERCANTILE EXCHANGE",
        "VIX FUTURES - CBOE FUTURES EXCHANGE")
FRED = ("NFCI", "STLFSI4", "BAA10Y", "T10Y2Y", "DGS2", "VXVCLS", "VXNCLS")


def get(url, retries=6):
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404 or i == retries - 1:
                raise
            time.sleep(min(60, 2 ** i * (5 if e.code == 429 else 1)))
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(min(60, 2 ** i))


def yahoo(sym):
    p2 = int(time.time())
    x = json.loads(get(f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}?period1=725846400&period2={p2}&interval=1d&events=div%7Csplit"))
    r = x["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    f = pd.DataFrame(dict(timestamp=pd.to_datetime(r["timestamp"], unit="s", utc=True), open=q["open"], high=q["high"], low=q["low"], close=q["close"], volume=q["volume"]))
    if r["indicators"].get("adjclose"):
        f["adjclose"] = r["indicators"]["adjclose"][0]["adjclose"]
    f["date"] = f["timestamp"].dt.tz_convert(r["meta"].get("exchangeTimezoneName", "America/New_York")).dt.date.astype(str)
    return f.dropna(subset=["close"]), dict(source="query1.finance.yahoo.com/v8/finance/chart", timezone=r["meta"].get("exchangeTimezoneName"),
                                            known_time="close of the exchange day 'date'")


def csv_frame(body, **kw):
    return pd.read_csv(io.BytesIO(body), **kw)


def vx_contracts():
    """Monthly VIX futures: expiry = 30 days before the 3rd Friday of the following month (Wednesday)."""
    out = []
    for y in range(2013, 2028):
        for m in range(1, 13):
            ny, nm = (y, m + 1) if m < 12 else (y + 1, 1)
            first = dt.date(ny, nm, 1)
            third_fri = first + dt.timedelta(days=(4 - first.weekday()) % 7 + 14)
            out.append(third_fri - dt.timedelta(days=30))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / f"data/snapshots/us_markets_{dt.date.today():%Y%m%d}"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mf = out / "manifest.json"
    man = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else dict(schema_version="us_markets_snapshot_v1", files={}, failed={})
    jobs = {}
    for s in YAHOO:
        jobs[f"yahoo/{s.replace('^', 'IDX_').replace('=', '_')}.parquet"] = lambda s=s: yahoo(s)
    for s in CBOE_IDX:
        def cb(s=s):
            url = f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{s}_History.csv"
            f = csv_frame(get(url))
            f.columns = [c.lower() for c in f.columns]
            f["date"] = pd.to_datetime(f["date"], format="mixed").dt.date.astype(str)
            return f, dict(source=url)
        jobs[f"cboe/{s}_History.parquet"] = cb
    for s in CBOE_PC:
        def pc(s=s):
            url = f"https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/{s}.csv"
            body = get(url).decode("utf-8", "replace").splitlines()
            start = next(i for i, l in enumerate(body) if l.upper().startswith("DATE"))
            f = pd.read_csv(io.StringIO("\n".join(body[start:])))
            f.columns = [c.strip().lower().replace(" ", "_") for c in f.columns]
            f["date"] = pd.to_datetime(f["date"].astype(str).str.strip(), format="mixed", errors="coerce").dt.date.astype(str)
            return f.dropna(subset=["date"]), dict(source=url, note="archive, ends 2019-10")
        jobs[f"cboe/pc_archive_{s}.parquet"] = pc

    def cboe_daily():
        days = pd.bdate_range("2019-10-07", dt.date.today() - dt.timedelta(days=1))

        def one(d):
            try:
                x = json.loads(get(f"https://cdn.cboe.com/data/us/options/market_statistics/daily/{d:%Y-%m-%d}_daily_options"))
            except urllib.error.HTTPError:
                return None
            row = {"date": f"{d:%Y-%m-%d}"}
            for r in x.get("ratios", []):
                row[r["name"].lower().replace(" ", "_").replace("/", "")] = pd.to_numeric(r["value"], errors="coerce")
            return row
        with ThreadPoolExecutor(8) as pool:
            rows = [r for r in pool.map(one, days) if r]
        return pd.DataFrame(rows), dict(source="https://cdn.cboe.com/data/us/options/market_statistics/daily/<date>_daily_options", note="ratios only")
    jobs["cboe/pc_daily_2019_on.parquet"] = cboe_daily

    def vx():
        def one(e):
            for d in (e, e - dt.timedelta(days=1), e + dt.timedelta(days=1)):
                try:
                    f = csv_frame(get(f"https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_{d:%Y-%m-%d}.csv"))
                    f["expiry"] = f"{d:%Y-%m-%d}"
                    return f
                except Exception:
                    continue
            return None
        with ThreadPoolExecutor(8) as pool:
            fs = [f for f in pool.map(one, vx_contracts()) if f is not None]
        f = pd.concat(fs, ignore_index=True)
        f.columns = [c.strip().lower().replace(" ", "_") for c in f.columns]
        return f, dict(source="https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_<expiry>.csv", contracts=len(fs))
    jobs["cboe/vx_futures_settlements.parquet"] = vx

    def cftc():
        names = ",".join("'" + n.replace("'", "''") + "'" for n in CFTC)
        url = "https://publicreporting.cftc.gov/resource/gpe5-46if.json?" + urllib.parse.urlencode({"$where": f"market_and_exchange_names in({names})", "$limit": 50000})
        f = pd.DataFrame(json.loads(get(url)))
        f["report_date"] = pd.to_datetime(f["report_date_as_yyyy_mm_dd"], utc=True)
        f["known_at"] = f["report_date"] + pd.Timedelta(days=4)
        return f, dict(source="https://publicreporting.cftc.gov/resource/gpe5-46if.json", markets=sorted(f["market_and_exchange_names"].unique()))
    jobs["cftc/tff_equity_vix.parquet"] = cftc

    def finra():
        url = "https://www.finra.org/sites/default/files/2021-03/margin-statistics.xlsx"
        body = get(url)
        (out / "finra").mkdir(exist_ok=True)
        (out / "finra" / "margin-statistics.xlsx").write_bytes(body)
        f = pd.read_excel(io.BytesIO(body))
        return f.astype(str), dict(source=url, note="raw workbook kept next to the parquet")
    jobs["finra/margin_statistics.parquet"] = finra
    for sid in FRED:
        def fr(sid=sid):
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=1990-01-01"
            f = csv_frame(get(url))
            f.columns = ["date", "value"]
            f["value"] = pd.to_numeric(f["value"], errors="coerce")
            return f.dropna(), dict(source=url)
        jobs[f"fred/{sid}.parquet"] = fr

    def run(item):
        rel, fn = item
        p = out / rel
        if p.exists():
            return rel, "exists", None
        try:
            f, meta = fn()
            p.parent.mkdir(parents=True, exist_ok=True)
            f.to_parquet(p, index=False)
            col = "date" if "date" in f.columns else ("trade_date" if "trade_date" in f.columns else f.columns[0])
            return rel, "ok", dict(**meta, rows=len(f), first=str(f[col].min()), last=str(f[col].max()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        except Exception as e:
            return rel, "failed", repr(e)[:300]

    with ThreadPoolExecutor(a.workers) as pool:
        for rel, status, info in pool.map(run, jobs.items()):
            if status == "ok":
                man["files"][rel] = info
                man["failed"].pop(rel, None)
            elif status == "failed":
                man["failed"][rel] = info
            print(rel, status, (info["rows"], info["first"], info["last"]) if status == "ok" else info, flush=True)
    man["fetched_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    mf.write_text(json.dumps(man, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
