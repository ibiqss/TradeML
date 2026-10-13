"""Coin Metrics community API (no key): daily exchange flows / exchange supply / MVRV for BTC and ETH.

Values are the CURRENT vintage (status 'flash'/'reviewed', recomputed later); exchange address attribution
is retrospective, so history is not point-in-time. Row stamped day D covers D 00:00..24:00 UTC.

Usage: python tools/agent_newtypes_coinmetrics_fetch.py OUT_DIR
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import requests

URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
METRICS = ["FlowInExNtv", "FlowOutExNtv", "FlowInExUSD", "FlowOutExUSD", "SplyExNtv", "SplyExUSD", "CapMVRVCur", "AdrActCnt", "PriceUSD"]


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for a in ("btc", "eth"):
        rows, params = [], dict(assets=a, metrics=",".join(METRICS), start_time="2021-01-01", end_time="2026-10-12",
                                frequency="1d", page_size=10000)
        url = URL
        while url:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            j = r.json()
            rows += j["data"]
            url, params = j.get("next_page_url"), None
        df = pd.DataFrame(rows)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        for m in METRICS:
            df[m] = pd.to_numeric(df[m], errors="coerce")
        df = df.set_index("time").sort_index()
        df.to_parquet(out / f"coinmetrics_{a}_daily.parquet")
        print(a, len(df), df.index[0], df.index[-1], df[METRICS].notna().sum().to_dict())


if __name__ == "__main__":
    main()
