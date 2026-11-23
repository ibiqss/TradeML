"""Download Binance USD-M daily OHLCV + funding settlements for the new-listing study.

Plan: analysis/reports/new_listing_20261122/PLAN_new_listing.md (commit e56b7e8a).
Universe: the 672 symbols of data/snapshots/universe_20261015 + BTCUSDT (hedge). Source: Binance Vision monthly archives through the S3 mirror
(data.binance.vision is not resolvable from this machine). Output OUT/<SYM>_1d.parquet, OUT/<SYM>_funding.parquet, OUT/manifest.json (sha256).
Usage: py tools/new_listing_data.py data/snapshots/listings_20261122
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
HDR = {"User-Agent": "research-client"}
UNIVERSE = Path("data/snapshots/universe_20261015/daily_quote_volume.parquet")
LAST_MONTH = "2026-10"


def get(url, tries=8):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(min(60, 2 * 2 ** k))
        except Exception:  # noqa: BLE001
            time.sleep(min(60, 2 * 2 ** k))
    raise RuntimeError(url)


def keys(prefix):
    out, marker = [], ""
    while True:
        x = get(f"{S3}?prefix={prefix}&marker={marker}").decode()
        ks = re.findall(r"<Key>([^<]+\.zip)</Key>", x)
        out += ks
        if "<IsTruncated>true</IsTruncated>" not in x or not ks:
            break
        marker = ks[-1]
    return [k for k in out if re.search(r"(\d{4}-\d{2})\.zip$", k) and re.search(r"(\d{4}-\d{2})\.zip$", k).group(1) <= LAST_MONTH]


def rows(key):
    b = get(f"{S3}/{key}")
    if not b:
        return []
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        raw = z.read(z.namelist()[0]).decode()
    return [line.split(",") for line in raw.splitlines() if line[:1].isdigit()]


ZIPS = ThreadPoolExecutor(128)  # month archives in parallel (one S3 request takes ~3-16 s from here; latency-bound)


def fetch(sym, out):
    kp, fp = out / f"{sym}_1d.parquet", out / f"{sym}_funding.parquet"
    if kp.exists():  # resume
        d = pd.read_parquet(kp)
        return dict(symbol=sym, kline_rows=len(d), funding_rows=len(pd.read_parquet(fp)) if fp.exists() else 0, first=str(d.index[0].date()), last=str(d.index[-1].date()))
    kl = [r for x in ZIPS.map(rows, keys(f"data/futures/um/monthly/klines/{sym}/1d/")) for r in x]
    fr = [r for x in ZIPS.map(rows, keys(f"data/futures/um/monthly/fundingRate/{sym}/")) for r in x]
    res = dict(symbol=sym, kline_rows=len(kl), funding_rows=len(fr))
    if kl:
        d = pd.DataFrame([(int(r[0]), *map(float, r[1:6]), float(r[7])) for r in kl], columns=["open_time", "open", "high", "low", "close", "volume", "quote_volume"])
        d["time"] = pd.to_datetime(d["open_time"], unit="ms", utc=True)
        d = d.drop_duplicates("time").sort_values("time").set_index("time").drop(columns="open_time")
        d.to_parquet(out / f"{sym}_1d.parquet")
        res.update(first=str(d.index[0].date()), last=str(d.index[-1].date()))
    if fr:
        f = pd.DataFrame([(int(r[0]), float(r[2])) for r in fr], columns=["calc_time", "rate"])
        f["time"] = pd.to_datetime(f["calc_time"], unit="ms", utc=True)
        f = f.drop_duplicates("time").sort_values("time").set_index("time")[["rate"]]
        f.to_parquet(out / f"{sym}_funding.parquet")
    return res


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    syms = sorted(pd.read_parquet(UNIVERSE).columns) + ["BTCUSDT"]
    def safe(s):
        try:
            return fetch(s, out)
        except RuntimeError as e:  # a symbol with a failed archive writes nothing; a rerun retries it
            return dict(symbol=s, kline_rows=0, funding_rows=0, failed=str(e))

    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(safe, syms))
    failed = [r["symbol"] for r in res if "failed" in r]
    if failed:
        print("failed (rerun to retry):", len(failed), failed)
        sys.exit(2)
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.parquet"))}
    man = dict(created_utc=pd.Timestamp.now(tz="UTC").isoformat(), source=S3, last_month=LAST_MONTH, symbols=len(syms),
               no_klines=[r["symbol"] for r in res if not r["kline_rows"]], no_funding=[r["symbol"] for r in res if not r["funding_rows"]], per_symbol=res, sha256=files)
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("symbols", len(syms), "no klines", len(man["no_klines"]), "no funding", len(man["no_funding"]))


if __name__ == "__main__":
    main()
