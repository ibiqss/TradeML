"""Download the daily Hyperliquid perp position snapshots from the free Hydromancer Reservoir archive and keep the BTC / ETH / SOL rows.

Source: s3://hydromancer-reservoir/global/snapshots/perp/all/date=YYYY-MM-DD/{block}_{timestamp_ms}.parquet (region ap-northeast-1,
requester pays: needs AWS credentials in the default profile; the first 100 GB of internet egress per month are free at AWS).
One row per user per market: size (signed), notional, entry price, liquidation price, leverage, account value. The snapshot time is in the
file name and is kept as `snapshot_ms`; it is the time the positions were known.
Each day is downloaded to a temporary file, filtered to MARKETS and written to OUT/perp/date=YYYY-MM-DD.parquet; existing days are skipped.
OUT/manifest.json lists every source key, its size, block, snapshot time, kept rows and the sha256 of the written file.

Usage: python tools/fetch_hydromancer.py [--out data/snapshots/hydromancer_YYYYMMDD] [--workers 4] [--limit N]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUCKET, PREFIX, REGION = "hydromancer-reservoir", "global/snapshots/perp/all/", "ap-northeast-1"
MARKETS = ("BTC", "ETH", "SOL")
COLUMNS = ("user", "market", "size", "notional", "entry_price", "liquidation_price", "leverage_type", "leverage", "account_value", "account_mode")
KEY = re.compile(r"date=(\d{4}-\d{2}-\d{2})/(\d+)_(\d+)\.parquet$")


def parse_key(key):
    """'.../date=2026-11-12/1217930000_1794441915209.parquet' -> (date, block, snapshot_ms); None when the key is not a snapshot file."""
    m = KEY.search(key)
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else None


def keep(table, markets=MARKETS, columns=COLUMNS):
    """Rows of the wanted markets (None = every market) and the wanted columns (missing optional columns are skipped)."""
    import pyarrow.compute as pc
    cols = [c for c in columns if c in table.column_names]
    if markets is None:
        return table.select(cols)
    return table.select(cols).filter(pc.is_in(table["market"], value_set=__import__("pyarrow").array(list(markets))))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def listing(s3):
    out, token = [], None
    while True:
        kw = dict(Bucket=BUCKET, Prefix=PREFIX, RequestPayer="requester")
        if token:
            kw["ContinuationToken"] = token
        r = s3.list_objects_v2(**kw)
        out += [(o["Key"], o["Size"]) for o in r.get("Contents", []) if parse_key(o["Key"])]
        if not r.get("IsTruncated"):
            return sorted(out)
        token = r["NextContinuationToken"]


def one(s3, key, size, out, markets=MARKETS):
    import pyarrow as pa
    import pyarrow.parquet as pq
    date, block, ms = parse_key(key)
    dest = out / "perp" / f"date={date}.parquet"
    if not dest.exists():
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.parquet"
            s3.download_file(BUCKET, key, str(raw), ExtraArgs={"RequestPayer": "requester"})
            t = keep(pq.read_table(raw), markets)
        t = t.append_column("snapshot_ms", pa.array([ms] * t.num_rows, pa.int64()))
        part = dest.with_suffix(".part")
        pq.write_table(t, part, compression="zstd")
        part.replace(dest)
    import pyarrow.parquet as pq2
    return dict(key=key, source_bytes=size, date=date, block=block, snapshot_ms=ms, rows=pq2.read_metadata(dest).num_rows, file=f"perp/{dest.name}", sha256=sha256(dest))


LIQ_PREFIX = "by_dex/hyperliquid/fills/perp/liquidations/"
LIQ_KEY = re.compile(r"date=(\d{4}-\d{2}-\d{2})/fills\.parquet$")


def liquidations(s3, out, workers):
    """Every liquidation fill of Hyperliquid's own perps (all markets, with wallet), one raw file per day, unchanged."""
    keys, token = [], None
    while True:
        kw = dict(Bucket=BUCKET, Prefix=LIQ_PREFIX, RequestPayer="requester")
        if token:
            kw["ContinuationToken"] = token
        r = s3.list_objects_v2(**kw)
        keys += [(o["Key"], o["Size"]) for o in r.get("Contents", []) if LIQ_KEY.search(o["Key"])]
        if not r.get("IsTruncated"):
            break
        token = r["NextContinuationToken"]
    (out / "liquidations").mkdir(parents=True, exist_ok=True)

    def run(item):
        key, size = item
        dest = out / "liquidations" / f"date={LIQ_KEY.search(key).group(1)}.parquet"
        try:
            if not dest.exists():
                part = dest.with_suffix(".part")
                s3.download_file(BUCKET, key, str(part), ExtraArgs={"RequestPayer": "requester"})
                part.replace(dest)
            return dict(key=key, source_bytes=size, file=f"liquidations/{dest.name}", sha256=sha256(dest))
        except Exception as e:
            return dict(key=key, error=f"{type(e).__name__}: {e}"[:300])

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(run, sorted(keys)))
    failed = [r for r in res if "error" in r]
    man = dict(source=f"s3://{BUCKET}/{LIQ_PREFIX}", region=REGION, fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), files=[r for r in res if "error" not in r], failed=failed)
    (out / "manifest_liquidations.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"liquidations: {len(res) - len(failed)} days written, {len(failed)} failed", flush=True)
    if failed:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / f"data/snapshots/hydromancer_{dt.date.today():%Y%m%d}"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dataset", choices=("snapshots", "liquidations"), default="snapshots")
    ap.add_argument("--all-markets", action="store_true", help="keep every perp market (2026-11-19, market-wide crowding study)")
    a = ap.parse_args()
    import boto3
    out = Path(a.out)
    if a.dataset == "liquidations":
        return liquidations(boto3.client("s3", region_name=REGION), out, a.workers)
    (out / "perp").mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3", region_name=REGION)
    keys = listing(s3)
    if a.limit:
        keys = keys[-a.limit:]
    print(f"{len(keys)} snapshot files, {sum(s for _, s in keys) / 1e9:.2f} GB at the source", flush=True)
    done, failed = [], []

    def run(item):
        try:
            for attempt in range(6):  # connection drops (2026-11-19: EndpointConnectionError runs): wait and retry the same day
                try:
                    return one(s3, item[0], item[1], out, None if a.all_markets else MARKETS)
                except Exception as e:
                    if "Connect" not in type(e).__name__ and "connect" not in str(e) or attempt == 5:
                        raise
                    __import__("time").sleep(30 * (attempt + 1))
        except Exception as e:  # one bad day must not stop the rest; it is listed in the manifest
            return dict(key=item[0], error=f"{type(e).__name__}: {e}"[:300])

    with ThreadPoolExecutor(a.workers) as ex:
        for n, r in enumerate(ex.map(run, keys), 1):
            (failed if "error" in r else done).append(r)
            if n % 20 == 0 or n == len(keys):
                print(f"{n}/{len(keys)} done, {len(failed)} failed", flush=True)
    man = dict(source=f"s3://{BUCKET}/{PREFIX}", region=REGION, fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), markets="all" if a.all_markets else list(MARKETS), columns=list(COLUMNS) + ["snapshot_ms"],
               known_time="snapshot_ms (state time in the source file name)", files=sorted(done, key=lambda x: x["date"]), failed=failed)
    (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"written {len(done)} days to {out}; failed {len(failed)}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
