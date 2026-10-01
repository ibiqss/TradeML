"""Build point-in-time quarterly top-100 U.S. common-stock universes."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from analysis.equity_research.evidence import artifact_metadata, write_json
from analysis.equity_research.xnys import calendar, session_offset


SCHEMA_VERSION = "equity_quarterly_universe_v1"
EXCLUDED_TYPES = {"ADR", "PFD", "WARRANT", "UNIT", "CEF", "ETF", "ETN"}
COMMON_TYPES = {"CS", "COMMON_STOCK", "COMMON STOCK"}


def quarter_first_sessions(start: date, end: date) -> list[pd.Timestamp]:
    output: list[pd.Timestamp] = []
    for year in range(start.year, end.year + 1):
        for month in (1, 4, 7, 10):
            anchor = pd.Timestamp(year=year, month=month, day=1)
            session = calendar().date_to_session(anchor, direction="next")
            if start <= session.date() <= end:
                output.append(session)
    return output


def _latest_reference(instruments: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    work = instruments.copy()
    if "as_of_date" in work:
        work = work.loc[pd.to_datetime(work["as_of_date"]) < pd.Timestamp(cutoff)]
        work = work.sort_values(["security_id", "as_of_date"]).drop_duplicates("security_id", keep="last")
    return work


def build_quarterly_universe(
    instruments: pd.DataFrame,
    daily_bars: pd.DataFrame,
    *,
    start: date,
    end: date,
    top_n: int = 100,
) -> pd.DataFrame:
    required = {"security_id", "ticker", "type", "list_date"}
    missing = required.difference(instruments.columns)
    if missing:
        raise ValueError(f"instrument master missing columns: {sorted(missing)}")
    bars = daily_bars.copy()
    bars["session_date"] = pd.to_datetime(bars["session_date"]).dt.date
    output: list[pd.DataFrame] = []
    for first_session in quarter_first_sessions(start, end):
        cutoff = first_session.date().isoformat()
        prior_sessions = [session_offset(first_session, offset).date() for offset in range(-20, 0)]
        previous = prior_sessions[-1]
        reference = _latest_reference(instruments, cutoff)
        type_ok = reference["type"].astype(str).str.upper().isin(COMMON_TYPES)
        exchange_ok = ~reference.get("primary_exchange", pd.Series("", index=reference.index)).astype(str).str.upper().eq("OTC")
        leveraged_ok = ~reference.get("is_leveraged_or_inverse", pd.Series(False, index=reference.index)).fillna(False).astype(bool)
        active_ok = pd.to_datetime(reference["list_date"]).dt.date <= session_offset(first_session, -252).date()
        if "delist_date" in reference:
            active_ok &= reference["delist_date"].isna() | (pd.to_datetime(reference["delist_date"], errors="coerce").dt.date >= first_session.date())
        eligible = reference.loc[type_ok & exchange_ok & leveraged_ok & active_ok].copy()
        window = bars.loc[bars["session_date"].isin(prior_sessions)]
        stats = window.assign(dollar_volume=window["close"] * window["volume"]).groupby("security_id").agg(
            completed_sessions=("session_date", "nunique"),
            median_dollar_volume=("dollar_volume", "median"),
        )
        prices = bars.loc[bars["session_date"] == previous, ["security_id", "close"]].rename(columns={"close": "price"})
        eligible = eligible.merge(stats, on="security_id", how="left").merge(prices, on="security_id", how="left")
        eligible = eligible.loc[
            (eligible["completed_sessions"] == 20)
            & (eligible["price"] >= 10.0)
            & (eligible["median_dollar_volume"] >= 50_000_000.0)
        ].copy()
        eligible = eligible.sort_values(["median_dollar_volume", "security_id"], ascending=[False, True]).head(top_n)
        eligible.insert(0, "universe_session", cutoff)
        eligible.insert(1, "rank", range(1, len(eligible) + 1))
        eligible["schema_version"] = SCHEMA_VERSION
        eligible["promotion_allowed"] = False
        output.append(eligible)
    return pd.concat(output, ignore_index=True) if output else pd.DataFrame()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instrument-master", type=Path, required=True)
    parser.add_argument("--daily-bars", type=Path, required=True)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--output-root", type=Path, default=Path("data/equity_research/universe"))
    args = parser.parse_args()
    instruments = pd.read_parquet(args.instrument_master)
    daily = pd.read_parquet(args.daily_bars)
    universe = build_quarterly_universe(instruments, daily, start=args.start, end=args.end, top_n=args.top_n)
    args.output_root.mkdir(parents=True, exist_ok=True)
    output = args.output_root / "quarterly_universe.parquet"
    universe.to_parquet(output, index=False)
    report = {
        **artifact_metadata(
            schema_version=SCHEMA_VERSION,
            parameters={"start": args.start.isoformat(), "end": args.end.isoformat(), "top_n": args.top_n,
                        "minimum_price": 10, "minimum_median_dollar_volume": 50_000_000, "minimum_listing_sessions": 252},
            source_paths=[args.instrument_master, args.daily_bars],
        ),
        "rows": len(universe), "quarterly_snapshots": int(universe["universe_session"].nunique()) if len(universe) else 0,
        "outputs": {"quarterly_universe": str(output)}, "missing_data_reasons": [],
    }
    report_path = args.output_root / "quarterly_universe_report.json"
    write_json(report_path, report)
    print(json.dumps({"rows": len(universe), "output": str(output), "report": str(report_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
