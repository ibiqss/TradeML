# -*- coding: utf-8 -*-
"""Download Binance Vision daily Futures metrics and retain OI context.

The public REST open-interest endpoint is short-window only.  Binance Vision
daily metrics archives contain 5-minute open-interest observations and are
therefore the canonical historical source for this research context.
"""

from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib import error as urllib_error
from urllib import request as urllib_request

import pandas as pd


BASE = "https://data.binance.vision/data/futures/um/daily/metrics"
OUTPUT_DIR = Path("data/futures_context")


def _url(symbol: str, day: pd.Timestamp) -> str:
    key = f"{symbol.upper()}USDT"
    date = day.strftime("%Y-%m-%d")
    return f"{BASE}/{key}/{key}-metrics-{date}.zip"


def _fetch_day(symbol: str, day: pd.Timestamp, retries: int = 2) -> tuple[pd.Timestamp, pd.DataFrame | None, str | None]:
    url = _url(symbol, day)
    last_error: str | None = None
    for attempt in range(retries + 1):
        try:
            request = urllib_request.Request(url, headers={"User-Agent": "TradeBOTU-metrics/1.0"})
            with urllib_request.urlopen(request, timeout=60) as response:
                payload = response.read()
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
                if not names:
                    return day, None, "zip_without_csv"
                with archive.open(names[0]) as handle:
                    frame = pd.read_csv(handle)
            return day, frame, None
        except urllib_error.HTTPError as exc:
            if exc.code == 404:
                return day, None, "missing"
            last_error = f"HTTP_{exc.code}"
        except (urllib_error.URLError, TimeoutError, OSError, zipfile.BadZipFile, ValueError) as exc:
            last_error = type(exc).__name__
        if attempt < retries:
            time.sleep(0.5 * (attempt + 1))
    return day, None, last_error or "unknown_error"


def download(symbol: str, start: str, end: str, workers: int = 12) -> tuple[pd.DataFrame, dict[str, object]]:
    days = list(pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D"))
    frames: list[pd.DataFrame] = []
    errors: dict[str, int] = {}
    fetched = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futures = [pool.submit(_fetch_day, symbol, day) for day in days]
        for future in as_completed(futures):
            day, frame, error = future.result()
            if frame is None:
                errors[error or "unknown_error"] = errors.get(error or "unknown_error", 0) + 1
                continue
            fetched += 1
            frames.append(frame)
    if not frames:
        return pd.DataFrame(), {"requested_days": len(days), "fetched_days": 0, "errors": errors}
    out = pd.concat(frames, ignore_index=True)
    out["create_time"] = pd.to_datetime(out["create_time"], errors="coerce")
    out = out.dropna(subset=["create_time"]).sort_values("create_time").drop_duplicates("create_time")
    for col in out.columns:
        if col not in {"create_time", "symbol"}:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.reset_index(drop=True), {"requested_days": len(days), "fetched_days": fetched, "errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Binance Vision Futures metrics OI history")
    parser.add_argument("--symbols", nargs="+", default=["SOL", "BTC", "ETH"])
    parser.add_argument("--start", default="2021-12-01")
    parser.add_argument("--end", default="")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="Merge the requested date range into an existing metrics parquet instead of replacing it.",
    )
    args = parser.parse_args()
    end = args.end or (pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None).normalize() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {"start": args.start, "end": end, "symbols": {}, "generated_at_utc": datetime.now(timezone.utc).isoformat()}
    for symbol in args.symbols:
        frame, stats = download(symbol, args.start, end, workers=args.workers)
        key = f"{symbol.upper()}USDT"
        path = output_dir / f"{key}_metrics_5m.parquet"
        existing_rows = 0
        if args.merge_existing and path.exists():
            existing = pd.read_parquet(path)
            existing_rows = int(len(existing))
            if not frame.empty:
                frame = pd.concat([existing, frame], ignore_index=True, sort=False)
                frame["create_time"] = pd.to_datetime(frame["create_time"], errors="coerce")
                frame = (
                    frame.dropna(subset=["create_time"])
                    .sort_values("create_time")
                    .drop_duplicates("create_time", keep="last")
                    .reset_index(drop=True)
                )
            else:
                frame = existing
        frame.to_parquet(path, index=False)
        report["symbols"][symbol.upper()] = {
            **stats,
            "merge_existing": bool(args.merge_existing),
            "existing_rows": existing_rows,
            "rows": int(len(frame)),
            "start": frame["create_time"].min().isoformat() if not frame.empty else None,
            "end": frame["create_time"].max().isoformat() if not frame.empty else None,
            "path": str(path),
        }
        print(f"{symbol.upper()}: rows={len(frame)} fetched_days={stats['fetched_days']} errors={stats['errors']}")
    report_path = Path("analysis/reports/metrics_oi_full_history_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
