"""Read-only provider coverage/quality inventory, NEVER a research gate.

No network, alpha, trials, clock reconstruction or writes to input stores.
An optional new output file cannot overwrite an earlier diagnostic report.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.features.market_context import SOURCES, SYMBOLS

PATHS = {
    "ohlcv_1h":("historical","1h","timestamp"),
    "spot_ohlcv_1h":("spot_historical","1h","timestamp"),
    "mark_price_1h":("futures_context","mark_price_1h","timestamp"),
    "index_price_1h":("futures_context","index_price_1h","timestamp"),
    "premium_index_1h":("futures_context","premium_index_1h","timestamp"),
    "metrics_5m":("futures_context","metrics_5m","create_time"),
    "open_interest_5m":("futures_context","open_interest_5m","timestamp"),
    "funding":("futures_context","funding","timestamp"),
    "aggtrades_1h":("microstructure","aggtrades_1h","timestamp"),
    "spot_aggtrades_1h":("microstructure_spot","aggtrades_1h","timestamp"),
    "bookdepth_1h":("orderbook_context","bookdepth_1h","timestamp"),
}


def inspect(path, kind, symbol, *, as_of, days):
    _, _, timestamp_column = PATHS[kind]
    result = dict(path=str(path), input_kind=kind, symbol=symbol, timestamp_column=timestamp_column,
                  point_in_time_status="NOT_VALIDATED", shadow_allowed=False)
    if not path.is_file(): return dict(result,status="MISSING")
    frame = pd.read_parquet(path)
    if timestamp_column not in frame: return dict(result,status="MALFORMED",reason="timestamp_column_missing")
    stamps = pd.to_datetime(frame[timestamp_column],errors="coerce",utc=True)
    if pd.api.types.is_numeric_dtype(frame[timestamp_column]):
        return dict(result,status="MALFORMED",reason="numeric timestamp requires declared epoch unit")
    invalid_times = int(stamps.isna().sum())
    if invalid_times or frame.empty:
        return dict(result,status="MALFORMED",invalid_timestamps=invalid_times)
    interval, cadence, _, supported = SOURCES[kind]
    left = as_of-pd.Timedelta(days=days)
    window = frame.loc[(stamps+pd.Timedelta(seconds=interval) >= left) & (stamps+pd.Timedelta(seconds=interval) <= as_of)]
    dates = pd.DatetimeIndex(stamps.loc[window.index])
    numeric = {}
    for column in sorted(supported & set(frame)):
        series = pd.to_numeric(window[column],errors="coerce")
        valid = np.isfinite(series.to_numpy(dtype=float))
        if kind != "premium_index_1h" and column not in {"funding_rate","agg_delta_volume","agg_delta_quote_volume","agg_large_delta_quote_10k","agg_large_delta_quote_50k"}:
            if column.startswith("book_imbalance_") or column == "agg_delta_ratio": valid &= series.between(-1,1).to_numpy()
            elif column == "agg_buyer_maker_trade_ratio": valid &= series.between(0,1).to_numpy()
            elif column in {"open","high","low","close","mark_price","open_interest","notional","sum_open_interest","sum_open_interest_value"} or kind == "metrics_5m": valid &= series.gt(0).to_numpy()
            else: valid &= series.ge(0).to_numpy()
        numeric[column] = dict(invalid_or_missing=int((~valid).sum()), rows=len(window))
    # An irregular funding calendar cannot be judged against a guessed 8h grid.
    gaps = None
    offgrid = None
    if cadence is not None and len(dates):
        unique = dates.unique().sort_values()
        expected = pd.date_range(unique[0],unique[-1],freq=pd.Timedelta(seconds=cadence))
        gaps = len(expected.difference(unique))
        offgrid = int((dates.asi8 % (cadence*10**9) != 0).sum())
    latest = stamps.max()+pd.Timedelta(seconds=interval)
    lag = max(0.,(as_of-latest).total_seconds())
    invalid = sum(v["invalid_or_missing"] for v in numeric.values())
    with path.open("rb") as stream: digest = hashlib.file_digest(stream,"sha256").hexdigest()
    return dict(result,status="REQUIRES_REFRESH" if lag > (cadence or 86400) else "QUALITY_ISSUES" if invalid or gaps or offgrid else "HISTORICAL_ONLY",
        sha256=digest, rows=len(frame), window_rows=len(window),
        first_observation=(stamps.min()+pd.Timedelta(seconds=interval)).isoformat(), last_observation=latest.isoformat(),
        freshness_lag_days=round(lag/86400,3), duplicate_timestamps=int(stamps.duplicated().sum()),
        timestamps_ordered=bool(stamps.is_monotonic_increasing), internal_window_missing_intervals=gaps, offgrid_intervals=offgrid,
        columns=numeric, timezone_basis="explicit_historical_UTC_compatibility_not_receipt_proof",
        funding_schedule_status="NOT_VALIDATED" if kind == "funding" else None)


def audit(root, *, as_of, days=730):
    stamp = pd.Timestamp(as_of)
    if stamp.tzinfo is None or pd.isna(stamp) or type(days) is not int or days < 1:
        raise ValueError("explicit aware as-of and positive day window required")
    stamp = stamp.tz_convert("UTC")
    rows = []
    for symbol in sorted(SYMBOLS):
        for kind,(directory,suffix,_) in PATHS.items():
            rows.append(inspect(Path(root)/"data"/directory/f"{symbol}USDT_{suffix}.parquet",kind,symbol,as_of=stamp,days=days))
    return dict(schema_version="market_context_inventory_v1",as_of=stamp.isoformat(),days=days,
        purpose="DIAGNOSTIC_DATA_INVENTORY_NOT_GATE_EVIDENCE",sources=rows, shadow_allowed=False,live_allowed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--as-of",required=True)
    parser.add_argument("--days",type=int,default=730)
    parser.add_argument("--save",type=Path)
    args = parser.parse_args()
    report = audit(args.root,as_of=args.as_of,days=args.days)
    encoded = json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)
    if args.save:
        args.save.parent.mkdir(parents=True,exist_ok=True)
        with args.save.open("x",encoding="utf-8") as stream: stream.write(encoded)
        for row in report["sources"]:
            print(f"{row['symbol']} {row['input_kind']}: {row['status']}; PIT={row['point_in_time_status']}")
        print(f"Saved new diagnostic: {args.save}")
    else: print(encoded)


if __name__ == "__main__": main()
