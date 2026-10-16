"""Full Deribit option trade history (BTC, ETH) from history.deribit.com, replacing the 8h-sampled pages of newtypes_20261013.

One parquet per currency and UTC day under OUT/<CUR>/<YYYY-MM-DD>.parquet (resumable: existing days are skipped; a day is written only
when its pagination finished). Pagination: get_last_trades_by_currency_and_time, sorting asc, count 1000, start = last trade timestamp,
trades deduplicated by trade_id; if a full page sits on a single millisecond the start advances 1 ms (recorded as ms_skips).
Usage: python tools/fetch_deribit_options_full.py [--out data/snapshots/deribit_options_full_20261016] [--workers 6] [--start 2022-01-01]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
API = "https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time"
COLS = ["timestamp", "trade_id", "instrument_name", "direction", "price", "mark_price", "iv", "index_price", "amount", "tick_direction",
        "block_trade_id", "liquidation", "combo_id", "trade_seq"]


def get(url, retries=8):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "TradeBOTU-research/1.0"}), timeout=60) as r:
                return json.loads(r.read())["result"]
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(min(60, 2 ** attempt))


def day(cur, d, out):
    p = out / cur / f"{d:%Y-%m-%d}.parquet"
    if p.exists():
        return cur, d, "skip", 0
    t0, t1 = int(d.timestamp() * 1000), int((d + pd.Timedelta(days=1)).timestamp() * 1000) - 1
    rows, seen, start, skips, pages = [], set(), t0, 0, 0
    while True:
        r = get(f"{API}?currency={cur}&kind=option&start_timestamp={start}&end_timestamp={t1}&count=1000&sorting=asc&include_old=true")
        tr = r.get("trades", [])
        pages += 1
        new = [x for x in tr if x["trade_id"] not in seen]
        for x in new:
            seen.add(x["trade_id"])
        rows += new
        if not r.get("has_more") or not tr:
            break
        last = tr[-1]["timestamp"]
        if last == start and not new:
            last += 1
            skips += 1
        start = last
    f = pd.DataFrame(rows).reindex(columns=COLS)
    f["timestamp"] = pd.to_datetime(f["timestamp"], unit="ms", utc=True)
    for c in ("block_trade_id", "combo_id", "tick_direction", "liquidation"):
        f[c] = f[c].astype("string")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    f.sort_values(["timestamp", "trade_id"]).to_parquet(tmp, index=False)
    tmp.replace(p)
    return cur, d, f"pages {pages} ms_skips {skips}", len(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/snapshots/deribit_options_full_20261016"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--start", default="2022-01-01")
    a = ap.parse_args()
    out = Path(a.out)
    last = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)
    days = pd.date_range(pd.Timestamp(a.start, tz="UTC"), last, freq="D")
    (out).mkdir(parents=True, exist_ok=True)
    (out / "README.json").write_text(json.dumps(dict(source=API, params="kind=option sorting=asc count=1000 include_old=true", currencies=["BTC", "ETH"],
                                                      first_day=str(days[0].date()), last_day=str(last.date()),
                                                      known_time="trade timestamp (exchange time); a day file is complete when present",
                                                      started_at=dt.datetime.now(dt.timezone.utc).isoformat()), indent=1), encoding="utf-8")
    n = total = 0
    with ThreadPoolExecutor(a.workers) as pool:
        futs = [pool.submit(day, cur, d, out) for d in days[::-1] for cur in ("BTC", "ETH")]  # newest first
        for f in as_completed(futs):
            cur, d, info, rows = f.result()
            n += 1
            total += rows
            if info != "skip" and (n % 20 == 0 or rows > 200000):
                print(f"{n}/{len(futs)} {cur} {d:%Y-%m-%d} {rows} rows {info} | total {total}", flush=True)
    print("done", n, total)


if __name__ == "__main__":
    main()
