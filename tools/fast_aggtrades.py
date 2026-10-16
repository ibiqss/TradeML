"""Fill missing daily aggTrades 1h partitions fast: process pool + pyarrow CSV reader, same aggregation as data/update_aggtrades.py.

The slow path (update_aggtrades: threads + pandas object parsing) is CPU-bound under the GIL. Here every worker process downloads one
Binance Vision daily archive, parses it with pyarrow into the same raw columns/dtypes and calls data.microstructure.aggregate_aggtrades
+ validate_aggtrade_frame + atomic_write_parquet, writing the same partition path. Existing partitions are never touched.
--verify DAY compares fast vs the original reader for one archive per symbol/market and exits.
After filling, rerun scripts/refresh_market_data_snapshot.py --only aggtrades to merge (it skips existing partitions).
Usage: python tools/fast_aggtrades.py --snapshot DIR --market futures|spot [--symbols BTC ETH SOL] [--start 2022-01-01] [--workers 12]
"""
from __future__ import annotations

import argparse
import io
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data import microstructure as ms  # noqa: E402
from data.update_aggtrades import data_vision_aggtrade_url, fetch_zip  # noqa: E402

COLS = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker", "is_best_match"]
TYPES = dict(agg_trade_id=pa.int64(), price=pa.float64(), quantity=pa.float64(), first_trade_id=pa.int64(), last_trade_id=pa.int64(),
             transact_time=pa.int64(), is_buyer_maker=pa.bool_(), is_best_match=pa.bool_())
ROLE = dict(futures="microstructure", spot="microstructure_spot")


def read_fast(body):
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        data = z.read(name)
    first = data[:data.find(b"\n")].decode()
    header = "transact_time" in first or "agg_trade_id" in first
    line = first if not header else data[len(first) + 1:data.find(b"\n", len(first) + 1)].decode()
    n = line.count(",") + 1
    cols = COLS[:n] if n <= len(COLS) else COLS + [f"extra_{i}" for i in range(n - len(COLS))]
    ro = pacsv.ReadOptions(column_names=cols, skip_rows=1 if header else 0, block_size=1 << 30)  # one block: inference sees every row
    use = ["price", "quantity", "transact_time", "is_buyer_maker"]  # the only columns aggregate_aggtrades reads (saves ~half the RAM)
    fixed = {c: TYPES[c] for c in use if c not in ("price", "quantity")}
    # price/quantity inferred like pandas (all-integer text -> int64), so the aggregated dtypes match the original reader
    co = pacsv.ConvertOptions(column_types=fixed, include_columns=use)
    t = pacsv.read_csv(io.BytesIO(data), read_options=ro, convert_options=co)
    del data
    return t.to_pandas(self_destruct=True)


def one(symbol, market, day, ctx):
    path = ms.aggtrade_partition_path(symbol, day, timeframe="1h", context_dir=ctx)
    if path.exists():
        return day, "skip", 0
    url = data_vision_aggtrade_url(symbol, day, market=market)
    try:
        body = fetch_zip(url, retries=6)
    except urllib.error.HTTPError as e:
        return day, ("missing" if e.code == 404 else f"HTTP {e.code}"), 0
    except Exception as e:  # noqa: BLE001
        return day, f"error {type(e).__name__}: {e}", 0
    agg = ms.aggregate_aggtrades(read_fast(body), symbol=symbol, timeframe="1h")
    err = ms.validate_aggtrade_frame(agg)
    if err:
        return day, f"invalid {err}", 0
    ms.atomic_write_parquet(agg, path)
    return day, "fetched", len(body)


def verify(symbols, market, day):
    for s in symbols:
        body = fetch_zip(data_vision_aggtrade_url(s, day, market=market))
        a = ms.aggregate_aggtrade_zip(body, symbol=s, timeframe="1h")
        b = ms.aggregate_aggtrades(read_fast(body), symbol=s, timeframe="1h")
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=False, rtol=1e-12, atol=1e-9)
        print("verify ok", s, market, day, len(a), "bars", f"{len(body) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--market", choices=("futures", "spot"), required=True)
    ap.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--verify")
    a = ap.parse_args()
    if a.verify:
        return verify(a.symbols, a.market, a.verify)
    ctx = Path(a.snapshot) / ROLE[a.market]
    last = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None) - pd.Timedelta(days=1)
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range(a.start, last, freq="D")]
    jobs = [(s, d) for s in a.symbols for d in days if not ms.aggtrade_partition_path(s, d, timeframe="1h", context_dir=ctx).exists()]
    print(f"{a.market}: {len(jobs)} missing partitions", flush=True)
    t0, done, mb, bad = time.time(), 0, 0.0, []
    with ProcessPoolExecutor(a.workers) as pool:
        futs = {pool.submit(one, s, a.market, d, ctx): (s, d) for s, d in jobs}
        for f in as_completed(futs):
            s, d = futs[f]
            day, status, size = f.result()
            done += 1
            mb += size / 1e6
            if status not in ("fetched", "skip"):
                bad.append((s, day, status))
            if done % 25 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"{done}/{len(jobs)} {mb:.0f} MB {mb / el:.1f} MB/s eta {(len(jobs) - done) * el / done / 60:.0f} min | not fetched {len(bad)}",
                      flush=True)
    for s, d, st in bad:
        print("NOT FETCHED", s, d, st)


if __name__ == "__main__":
    main()
