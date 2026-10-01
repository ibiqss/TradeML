# -*- coding: utf-8 -*-
"""Download completed Binance COIN-M quarterly BTCUSD 1h contracts."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import tempfile
from urllib import error, request
import zipfile

import pandas as pd


BASE_URL = "https://data.binance.vision/data/futures/cm/monthly/klines"
OUTPUT_DIR = Path("data/delivery_futures")
KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "base_asset_volume",
    "num_trades",
    "taker_buy_volume",
    "taker_buy_base_asset_volume",
    "ignore",
]


def completed_btc_quarterly_symbols(
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> list[str]:
    start = pd.Timestamp(start).tz_localize(None)
    end = pd.Timestamp(end).tz_localize(None)
    quarter_ends = pd.date_range(
        start=start - pd.DateOffset(months=3),
        end=end + pd.DateOffset(months=3),
        freq="QE-DEC",
    )
    symbols: list[str] = []
    for quarter_end in quarter_ends:
        expiry = quarter_end
        while expiry.weekday() != 4:
            expiry -= pd.Timedelta(days=1)
        if start <= expiry <= end:
            symbols.append(f"BTCUSD_{expiry:%y%m%d}")
    return symbols


def _months_for_symbol(symbol: str) -> list[pd.Period]:
    expiry = pd.to_datetime(symbol.rsplit("_", 1)[1], format="%y%m%d")
    return list(
        pd.period_range(
            (expiry - pd.DateOffset(months=6)).to_period("M"),
            expiry.to_period("M"),
            freq="M",
        )
    )


def _download_month(symbol: str, month: pd.Period) -> pd.DataFrame | None:
    name = f"{symbol}-1h-{month}.zip"
    url = f"{BASE_URL}/{symbol}/1h/{name}"
    try:
        with request.urlopen(url, timeout=30) as response:
            payload = response.read()
    except error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        csv_name = archive.namelist()[0]
        with archive.open(csv_name) as handle:
            raw = pd.read_csv(handle, header=None)
    if raw.empty:
        return None
    if str(raw.iloc[0, 0]).lower() in {"open_time", "open time"}:
        raw = raw.iloc[1:].reset_index(drop=True)
    raw = raw.iloc[:, : len(KLINE_COLUMNS)]
    raw.columns = KLINE_COLUMNS
    raw["timestamp"] = pd.to_datetime(
        pd.to_numeric(raw["open_time"], errors="coerce"),
        unit="ms",
        utc=True,
    ).dt.tz_localize(None)
    for column in ("open", "high", "low", "close", "volume", "base_asset_volume"):
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw["num_trades"] = pd.to_numeric(raw["num_trades"], errors="coerce")
    return raw[
        [
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "base_asset_volume",
            "num_trades",
        ]
    ].dropna(subset=["timestamp", "open", "close"])


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f"{path.stem}.",
            suffix=".tmp.parquet",
            dir=path.parent,
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
        frame.to_parquet(temp_path, index=False)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def update_completed_contracts(
    *,
    start: str,
    end: str,
    dry_run: bool = False,
) -> dict:
    symbols = completed_btc_quarterly_symbols(
        pd.Timestamp(start),
        pd.Timestamp(end),
    )
    rows = []
    for symbol in symbols:
        chunks = [
            chunk
            for month in _months_for_symbol(symbol)
            if (chunk := _download_month(symbol, month)) is not None
        ]
        frame = (
            pd.concat(chunks, ignore_index=True)
            .drop_duplicates("timestamp", keep="last")
            .sort_values("timestamp")
            .reset_index(drop=True)
            if chunks
            else pd.DataFrame()
        )
        path = OUTPUT_DIR / f"{symbol}_1h.parquet"
        if not dry_run and not frame.empty:
            _atomic_parquet(frame, path)
        rows.append(
            {
                "symbol": symbol,
                "rows": int(len(frame)),
                "start": (
                    frame["timestamp"].min().isoformat()
                    if not frame.empty
                    else None
                ),
                "end": (
                    frame["timestamp"].max().isoformat()
                    if not frame.empty
                    else None
                ),
                "path": str(path),
                "written": bool(not dry_run and not frame.empty),
            }
        )
    return {
        "dataset": "binance_coin_m_completed_quarterly_1h",
        "symbols": rows,
        "dry_run": dry_run,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2026-07-03")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--save-report",
        default="analysis/reports/delivery_futures_update_report.json",
    )
    args = parser.parse_args()
    report = update_completed_contracts(
        start=args.start,
        end=args.end,
        dry_run=args.dry_run,
    )
    path = Path(args.save_report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
