"""Fetch cross-asset macro (FRED CSV, no key) and retail-attention (Wikimedia pageviews) daily series into an immutable snapshot.

FRED: SP500, NASDAQCOM, VIXCLS, DTWEXBGS (broad dollar), DGS10, DFII10 (10y real), T10YIE, BAMLH0A0HYM2 (HY OAS), from 2021-06-01.
Known-time convention (conservative; FRED itself publishes with a lag): equity / VIX close of day D usable at D+1 00:00 UTC (US close
20:00-21:15 UTC); yields / HY OAS at D+2 00:00; broad dollar (weekly H.10 release) at D+7 00:00.
Wikimedia: en.wikipedia user pageviews for Bitcoin, Ethereum, Solana_(blockchain_platform), Cryptocurrency; day D usable at D+2 00:00.
Output data/snapshots/macro_attention_<date>/ with raw CSV/JSON, parquet and manifest.json (urls, rows, ranges, sha256, known-time).
Usage: python tools/fetch_macro_attention.py [--out DIR]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AGENT = {"User-Agent": "TradeBOTU-research/1.0 (personal research; contact via repository owner)"}
FRED = dict(SP500=1, NASDAQCOM=1, VIXCLS=1, DTWEXBGS=7, DGS10=2, DFII10=2, T10YIE=2, BAMLH0A0HYM2=2)
WIKI = ("Bitcoin", "Ethereum", "Solana_(blockchain_platform)", "Cryptocurrency")


def get(url):
    for i in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
                return r.read()
        except Exception:
            if i == 4:
                raise
            time.sleep(5 * (i + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / f"data/snapshots/macro_attention_{dt.date.today():%Y%m%d}"))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    man = dict(schema_version="macro_attention_snapshot_v1", fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(), files={})
    frames = {}
    for sid, lag in FRED.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2021-06-01"
        body = get(url)
        (out / "raw" / f"fred_{sid}.csv").write_bytes(body)
        f = pd.read_csv(io.BytesIO(body))
        f.columns = ["date", "value"]
        f["value"] = pd.to_numeric(f["value"], errors="coerce")
        f["date"] = pd.to_datetime(f["date"], utc=True)
        f["known_at"] = f["date"] + pd.Timedelta(days=lag)
        frames[f"fred_{sid}"] = (f.dropna(), dict(source=url, known_lag_days=lag))
    end = (dt.date.today() - dt.timedelta(days=1)).strftime("%Y%m%d")
    for art in WIKI:
        url = f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/{art}/daily/20210601/{end}"
        body = get(url)
        (out / "raw" / f"wiki_{art.split('_')[0]}.json").write_bytes(body)
        f = pd.DataFrame(json.loads(body)["items"])[["timestamp", "views"]]
        f["date"] = pd.to_datetime(f["timestamp"], format="%Y%m%d%H", utc=True)
        f = f.rename(columns={"views": "value"})[["date", "value"]]
        f["known_at"] = f["date"] + pd.Timedelta(days=2)
        frames[f"wiki_{art.split('_')[0]}"] = (f, dict(source=url, known_lag_days=2))
    for name, (f, meta) in frames.items():
        p = out / f"{name}.parquet"
        f.to_parquet(p, index=False)
        man["files"][p.name] = dict(**meta, rows=len(f), first=str(f["date"].min().date()), last=str(f["date"].max().date()),
                                    sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        print(name, len(f), f["date"].min().date(), f["date"].max().date(), flush=True)
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
