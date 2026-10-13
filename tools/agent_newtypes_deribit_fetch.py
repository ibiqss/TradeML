"""Sampled Deribit option trades (public history API, no key) for daily put/call + skew series.

Sampling (full history is ~15-40k option trades/day/currency, ~17-40 requests/day -> too heavy):
for every UTC day D and every window start H in WINDOWS, take the FIRST page (<=1000 trades, sorted asc)
of get_last_trades_by_currency_and_time(kind=option) starting at D+H. So each day has up to 3x1000 trades
covering roughly 3 x (0.5..3) hours. Stored compactly per month (resumable).

Usage: python tools/agent_newtypes_deribit_fetch.py CURRENCY CHUNK_DIR [START] [END]
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

URL = "https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time"
WINDOWS = (0, 8, 16)
FIELDS = ("timestamp", "instrument_name", "iv", "index_price", "price", "mark_price", "amount", "direction", "trade_id")
_local = {}


def session():
    import threading
    t = threading.get_ident()
    if t not in _local:
        _local[t] = requests.Session()
    return _local[t]


def fetch(cur, day, hour):
    s = int((day + pd.Timedelta(hours=hour)).timestamp() * 1000)
    params = dict(currency=cur, kind="option", start_timestamp=s, end_timestamp=s + 8 * 3600 * 1000 - 1, count=1000, sorting="asc")
    for attempt in range(8):
        try:
            r = session().get(URL, params=params, timeout=60)
            if r.status_code == 200:
                res = r.json()["result"]
                rows = [{k: t.get(k) for k in FIELDS} for t in res["trades"]]
                df = pd.DataFrame(rows, columns=list(FIELDS))
                df["window_start"] = pd.Timestamp(s, unit="ms", tz="UTC")
                df["page_has_more"] = bool(res.get("has_more"))
                return df
            time.sleep(2 + 3 * attempt)
        except Exception:
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"failed {cur} {day} {hour}")


def main():
    cur, chunk_dir = sys.argv[1], Path(sys.argv[2])
    start = pd.Timestamp(sys.argv[3] if len(sys.argv) > 3 else "2022-01-01", tz="UTC")
    end = pd.Timestamp(sys.argv[4] if len(sys.argv) > 4 else "2026-10-12", tz="UTC")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    months = pd.date_range(start, end, freq="MS", tz="UTC")
    with ThreadPoolExecutor(4) as ex:
        for m0 in months:
            out = chunk_dir / f"{cur}_{m0:%Y%m}.parquet"
            if out.exists():
                continue
            m1 = min(m0 + pd.offsets.MonthBegin(1), end + pd.Timedelta(days=1))
            jobs = [(d, h) for d in pd.date_range(m0, m1 - pd.Timedelta(days=1), freq="D", tz="UTC") for h in WINDOWS]
            t0 = time.time()
            parts = list(ex.map(lambda j: fetch(cur, *j), jobs))
            df = pd.concat(parts, ignore_index=True)
            df["direction"] = df["direction"].astype("category")
            df.to_parquet(out, compression="zstd", index=False)
            print(cur, f"{m0:%Y-%m}", len(jobs), "req", len(df), "trades", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
