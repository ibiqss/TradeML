"""Refresh BTC/ETH/SOL research data into a NEW dated snapshot directory.

Registrations pin data/<role>/*.parquet by path + SHA-256, so the canonical
files are never rewritten here: they are copied into the snapshot first and
only the copies are extended. New registrations pin the snapshot paths.

Requires network access to fapi/api.binance.com and data.binance.vision.

Usage:
  python scripts/refresh_market_data_snapshot.py --snapshot data/snapshots/refresh_20261008
  python scripts/refresh_market_data_snapshot.py --snapshot ... --only futures_context
  python scripts/refresh_market_data_snapshot.py --snapshot data/snapshots/refresh_20261011       --seed-from data/snapshots/refresh_20261008 --backfill-start 2022-01-01

Every step honours --backfill-start: daily Vision partitions that already
exist are skipped, so seeding from an earlier snapshot downloads only gaps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))

STEPS = ("historical", "futures_context", "mark_5m", "metrics", "open_interest", "aggtrades", "spot", "orderbook")
HOURLY_CONTEXTS = ("funding", "mark_price", "index_price", "premium_index")
AGGTRADE_WORKERS = 4
AGGTRADE_MARKETS = ("futures", "spot")


def seed_from(snapshot, source):
    """Copy an earlier snapshot (incl. its repaired candles/partitions); never overwrite."""
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if not path.is_file() or relative.parts[0] in {".snapshots", "reports", "superseded"} or relative.name == "manifest.json":
            continue
        if any(part == ".snapshots" for part in relative.parts):
            continue
        target = snapshot / relative
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def seed(snapshot, symbols):
    """Copy canonical inputs once; never overwrite an existing snapshot file."""
    files = []
    for s in symbols:
        k = f"{s}USDT"
        files += [f"historical/{k}_1h.parquet", f"historical/{k}_5m.parquet",
                  f"futures_context/{k}_funding.parquet", f"futures_context/{k}_metrics_5m.parquet",
                  f"futures_context/{k}_open_interest_5m.parquet", f"futures_context/{k}_open_interest_1h.parquet",
                  *(f"futures_context/{k}_{c}_1h.parquet" for c in ("mark_price", "index_price", "premium_index")),
                  f"microstructure/{k}_aggtrades_1h.parquet", f"microstructure_spot/{k}_aggtrades_1h.parquet",
                  f"spot_historical/{k}_1h.parquet", f"orderbook_context/{k}_bookdepth_1h.parquet"]
    for relative in files:
        source, target = ROOT / "data" / relative, snapshot / relative
        if source.exists() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    for role, partition in (("microstructure", "daily_aggtrades_1h"), ("microstructure_spot", "daily_aggtrades_1h"),
                            ("orderbook_context", "daily_bookdepth_1h")):
        for s in symbols:
            source = ROOT / "data" / role / partition / f"{s}USDT"
            if source.exists():
                shutil.copytree(source, snapshot / role / partition / f"{s}USDT", dirs_exist_ok=True)


def first_last(path):
    table = pd.read_parquet(path)
    column = next((c for c in ("timestamp", "create_time", "funding_time") if c in table.columns), None)
    stamps = pd.to_datetime(table[column] if column else table.index, utc=True, errors="coerce").dropna()
    return (stamps.min(), stamps.max(), len(table)) if len(stamps) else (None, None, len(table))


def days_since(start):
    return (datetime.now(timezone.utc) - pd.Timestamp(start, tz="UTC").to_pydatetime()).days + 2


def run_historical(snapshot, symbols, start):
    import update_historical as uh
    target = snapshot / "historical"
    target.mkdir(parents=True, exist_ok=True)
    uh._output_path = lambda key, tf, fmt="parquet": target / f"{key.upper()}USDT_{tf}.{'csv' if fmt == 'csv' else 'parquet'}"
    for s in symbols:
        for tf in ("1h", "5m"):
            uh.update_symbol(s, days=days_since(start), timeframe=tf, full=False)


def run_futures_context(snapshot, symbols, start):
    from update_futures_context import update_context
    directory = snapshot / "futures_context"
    for s in symbols:
        for context in HOURLY_CONTEXTS:
            path = directory / (f"{s}USDT_funding.parquet" if context == "funding" else f"{s}USDT_{context}_1h.parquet")
            first = first_last(path)[0] if path.exists() else None
            # Full refetch only when the copy starts after the backfill start;
            # the refetched range is then a superset of the copied rows.
            full = first is None or first > pd.Timestamp(start, tz="UTC")
            report = update_context(s, context, days=days_since(start), timeframe="1h", full=full, context_dir=directory)
            print(s, context, "full" if full else "incremental", report["fetched_rows"], report["validation_errors"] or "OK")


def run_mark_5m(snapshot, symbols, start):
    from update_futures_context import update_context
    for s in symbols:
        path = snapshot / "futures_context" / f"{s}USDT_mark_price_5m.parquet"
        first = first_last(path)[0] if path.exists() else None
        full = first is None or first > pd.Timestamp(start, tz="UTC")
        report = update_context(s, "mark_price", days=days_since(start), timeframe="5m", full=full,
                                context_dir=snapshot / "futures_context")
        print(s, "mark_price_5m", report["fetched_rows"], report["validation_errors"] or "OK")


def run_metrics(snapshot, symbols, start):
    directory = snapshot / "futures_context"
    lasts = [first_last(directory / f"{s}USDT_metrics_5m.parquet")[1] for s in symbols
             if (directory / f"{s}USDT_metrics_5m.parquet").exists()]
    begin = (min(lasts) - timedelta(days=1)).strftime("%Y-%m-%d") if lasts else "2021-12-01"
    # update_metrics.py always writes this report into analysis/reports/;
    # keep that legacy area untouched and file the report with the snapshot.
    report = ROOT / "analysis/reports/metrics_oi_full_history_report.json"
    preexisting = report.exists()
    subprocess.run([sys.executable, str(ROOT / "data/update_metrics.py"), "--symbols", *symbols, "--start", begin,
                    "--output-dir", str(directory), "--merge-existing"], check=True)
    if report.exists() and not preexisting:
        (snapshot / "reports").mkdir(exist_ok=True)
        shutil.move(str(report), snapshot / "reports" / f"metrics_update_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json")


def run_open_interest(snapshot, symbols, start):
    """Full-history OI in the REST file format.

    History comes from the Data Vision metrics archive: its create_time is the
    START of the 5m interval, REST openInterestHist stamps the END, so
    create_time + 5 min == REST timestamp (exact on the 30-day overlap for all
    three symbols, 2026-10-08). The REST window (last 30 days only) is merged
    on top and also fills intervals missing from Vision.
    """
    from update_open_interest import fetch
    directory = snapshot / "futures_context"
    columns = ["symbol", "sum_open_interest", "sum_open_interest_value", "cmc_circulating_supply", "timestamp"]
    for s in symbols:
        metrics = pd.read_parquet(directory / f"{s}USDT_metrics_5m.parquet")
        vision = pd.DataFrame(dict(symbol=s, sum_open_interest=metrics["sum_open_interest"].astype(float),
            sum_open_interest_value=metrics["sum_open_interest_value"].astype(float), cmc_circulating_supply=float("nan"),
            timestamp=pd.to_datetime(metrics["create_time"]) + pd.Timedelta(minutes=5)))
        for period in ("5m", "1h"):
            path = directory / f"{s}USDT_open_interest_{period}.parquet"
            history = vision if period == "5m" else vision[vision["timestamp"].dt.minute == 0]
            rest = [pd.read_parquet(path)] if path.exists() else []
            # 29, not 30: a start exactly at Binance's 30-day edge is rejected
            # with HTTP 400 when the local clock trails the exchange clock.
            rest.append(fetch(s, days=29, period=period))
            rest = pd.concat(rest, ignore_index=True).reindex(columns=columns)
            overlap = history.merge(rest, on="timestamp", suffixes=("_v", "_r"))
            mismatched = int(((overlap.sum_open_interest_v - overlap.sum_open_interest_r).abs()
                              > 1e-9 * overlap.sum_open_interest_r.abs()).sum())
            merged = (pd.concat([history.reindex(columns=columns), rest], ignore_index=True)
                      .dropna(subset=["timestamp", "sum_open_interest"])
                      .drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True))
            merged.to_parquet(path, index=False)
            print(s, f"open_interest_{period}", len(merged), merged.timestamp.min(), "->", merged.timestamp.max(),
                  f"overlap={len(overlap)} mismatched={mismatched}")


def run_aggtrades(snapshot, symbols, start):
    from update_aggtrades import update_aggtrades
    yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
    for market, role in (("futures", "microstructure"), ("spot", "microstructure_spot")):
        if market not in AGGTRADE_MARKETS:
            continue
        for s in symbols:
            # Existing daily partitions are skipped, so the full range costs only its gaps.
            report = update_aggtrades(s, market=market, start_date=start, end_date=yesterday,
                                      context_dir=snapshot / role, timeframe="1h", workers=AGGTRADE_WORKERS)
            print(s, market, "aggtrades", {k: report.get(k) for k in ("start_date", "end_date", "fetched_partitions", "rows")})


def run_spot(snapshot, symbols, start):
    import update_spot_historical as us
    us.OUTPUT_DIR = snapshot / "spot_historical"
    for s in symbols:
        path = us.OUTPUT_DIR / f"{s}USDT_1h.parquet"
        aside = snapshot / "superseded" / "spot_historical" / path.name
        if path.exists() and not aside.exists() and first_last(path)[0] > pd.Timestamp(start, tz="UTC"):
            # The updater only appends; refetch the whole range ONCE and keep the old copy aside.
            # If the exchange cannot reach `start`, later runs append (the superseded copy is never overwritten).
            aside.parent.mkdir(parents=True, exist_ok=True)
            path.replace(aside)
        print(s, "spot", us.update_symbol(s, timeframe="1h", days=days_since(start)).get("rows"))


def run_orderbook(snapshot, symbols, start):
    from update_orderbook_context import update_orderbook_context
    yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
    for s in symbols:
        report = update_orderbook_context(s, start_date=start, end_date=yesterday, context_dir=snapshot / "orderbook_context")
        print(s, "bookdepth", {k: report.get(k) for k in ("start_date", "end_date", "rows")})


def manifest(snapshot):
    rows = []
    for path in sorted(snapshot.rglob("*.parquet")):
        if any(part.startswith("daily_") or part == "superseded" for part in path.parts):
            continue
        first, last, count = first_last(path)
        rows.append(dict(path=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         rows=count, first=str(first), last=str(last)))
    payload = dict(schema_version="market_data_snapshot_manifest_v1", created_at=datetime.now(timezone.utc).isoformat(),
                   note="Copies of canonical data extended in place; canonical pinned files untouched. "
                        "Historical files carry no receipt-time proof.", files=rows)
    (snapshot / "manifest.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    for row in rows:
        print(f"{row['path']:75s} {row['rows']:>9} {row['first'][:16]} -> {row['last'][:16]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    parser.add_argument("--backfill-start", default="2023-09-01")
    parser.add_argument("--only", nargs="+", choices=STEPS, default=list(STEPS))
    parser.add_argument("--seed-from", help="earlier snapshot to copy first instead of the canonical data/ files")
    parser.add_argument("--aggtrade-workers", type=int, default=AGGTRADE_WORKERS, help="parallel daily archives held in memory")
    parser.add_argument("--aggtrade-markets", nargs="+", choices=("futures", "spot"), default=["futures", "spot"],
                        help="aggTrades markets to fill (spot history is ~25x larger to download)")
    args = parser.parse_args()
    globals()["AGGTRADE_MARKETS"] = tuple(args.aggtrade_markets)
    globals()["AGGTRADE_WORKERS"] = max(1, args.aggtrade_workers)
    snapshot = (ROOT / args.snapshot).resolve()
    snapshot.relative_to((ROOT / "data").resolve())
    if args.seed_from:
        source = (ROOT / args.seed_from).resolve(strict=True)
        source.relative_to((ROOT / "data" / "snapshots").resolve())
        seed_from(snapshot, source)
    seed(snapshot, args.symbols)
    for step in STEPS:
        if step in args.only:
            print(f"== {step}", flush=True)
            globals()["run_" + step](snapshot, args.symbols, args.backfill_start)
    manifest(snapshot)


if __name__ == "__main__":
    main()
