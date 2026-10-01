"""Canonicalize Massive minute aggregates with exchange-calendar sessions."""

from __future__ import annotations

from datetime import date
from typing import Any

import exchange_calendars as xcals
import pandas as pd

from analysis.equity_research.xnys import expected_regular_minutes


MASSIVE_COLUMN_MAP = {
    "o": "open",
    "h": "high",
    "l": "low",
    "c": "close",
    "v": "volume",
    "vw": "vwap",
    "n": "transactions",
}


def xnys_session_bounds(session_date: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    calendar = xcals.get_calendar("XNYS")
    key = session_date.isoformat()
    schedule = calendar.schedule.loc[key:key]
    if schedule.empty:
        raise ValueError(f"{key} is not an XNYS trading session")
    row = schedule.iloc[0]
    return pd.Timestamp(row["open"]), pd.Timestamp(row["close"])


def canonicalize_massive_minutes(
    symbol: str,
    session_date: date,
    rows: list[dict[str, Any]],
    *,
    security_id: str | None = None,
) -> pd.DataFrame:
    """Convert provider rows without discarding extended-session observations."""

    columns = [
        "security_id",
        "symbol_as_of_bar",
        "timestamp_utc",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "vwap",
        "transactions",
        "session",
        "provider",
        "feed",
        "adjusted",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(rows).rename(columns=MASSIVE_COLUMN_MAP)
    required = {"t", "open", "high", "low", "close", "volume"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Massive minute rows missing fields: {missing}")

    frame["timestamp_utc"] = pd.to_datetime(frame.pop("t"), unit="ms", utc=True)
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if "vwap" not in frame:
        frame["vwap"] = pd.NA
    if "transactions" not in frame:
        frame["transactions"] = pd.NA

    market_open, market_close = xnys_session_bounds(session_date)
    frame["session"] = "postmarket"
    frame.loc[frame["timestamp_utc"] < market_open, "session"] = "premarket"
    regular = (frame["timestamp_utc"] >= market_open) & (frame["timestamp_utc"] < market_close)
    frame.loc[regular, "session"] = "regular"
    frame["security_id"] = security_id or f"TICKER_FIXTURE_{symbol.upper()}"
    frame["symbol_as_of_bar"] = symbol.upper()
    frame["provider"] = "Massive"
    frame["feed"] = "US_STOCKS_SIP_AGGREGATES"
    frame["adjusted"] = False
    return frame[columns].sort_values("timestamp_utc", kind="stable").reset_index(drop=True)


def canonicalize_massive_window(
    symbol: str,
    rows: list[dict[str, Any]],
    *,
    security_id: str | None = None,
) -> pd.DataFrame:
    """Canonicalize a multi-session response and retain extended-session rows."""

    if not rows:
        return canonicalize_massive_minutes(symbol, date(2000, 1, 3), [], security_id=security_id)
    frame = pd.DataFrame(rows).rename(columns=MASSIVE_COLUMN_MAP)
    if "t" not in frame:
        raise ValueError("Massive minute rows missing field: t")
    required = {"open", "high", "low", "close", "volume"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Massive minute rows missing fields: {missing}")

    frame["timestamp_utc"] = pd.to_datetime(frame.pop("t"), unit="ms", utc=True)
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if "vwap" not in frame:
        frame["vwap"] = pd.NA
    if "transactions" not in frame:
        frame["transactions"] = pd.NA

    local_dates = frame["timestamp_utc"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    calendar = xcals.get_calendar("XNYS")
    schedule = calendar.schedule.loc[local_dates.min():local_dates.max(), ["open", "close"]].copy()
    schedule.index = schedule.index.strftime("%Y-%m-%d")
    market_open = pd.to_datetime(local_dates.map(schedule["open"]), utc=True, errors="coerce")
    market_close = pd.to_datetime(local_dates.map(schedule["close"]), utc=True, errors="coerce")
    valid_session = market_open.notna() & market_close.notna()
    frame = frame.loc[valid_session].copy()
    market_open = market_open.loc[valid_session]
    market_close = market_close.loc[valid_session]
    frame["session"] = "postmarket"
    frame.loc[frame["timestamp_utc"] < market_open, "session"] = "premarket"
    regular = (frame["timestamp_utc"] >= market_open) & (frame["timestamp_utc"] < market_close)
    frame.loc[regular, "session"] = "regular"
    frame["security_id"] = security_id or f"TICKER_FIXTURE_{symbol.upper()}"
    frame["symbol_as_of_bar"] = symbol.upper()
    frame["provider"] = "Massive"
    frame["feed"] = "US_STOCKS_SIP_AGGREGATES"
    frame["adjusted"] = False
    columns = [
        "security_id", "symbol_as_of_bar", "timestamp_utc", "open", "high", "low", "close",
        "volume", "vwap", "transactions", "session", "provider", "feed", "adjusted",
    ]
    return frame[columns].sort_values("timestamp_utc", kind="stable").reset_index(drop=True)


def aggregate_regular_15m(minutes: pd.DataFrame) -> pd.DataFrame:
    """Build regular-session 15-minute bars anchored to the XNYS open."""

    if minutes.empty:
        return pd.DataFrame()
    regular = minutes.loc[minutes["session"] == "regular"].copy()
    if regular.empty:
        return pd.DataFrame()

    outputs: list[pd.DataFrame] = []
    regular["session_date"] = regular["timestamp_utc"].dt.tz_convert("America/New_York").dt.date
    for (security_id, symbol, day), group in regular.groupby(
        ["security_id", "symbol_as_of_bar", "session_date"], sort=True
    ):
        is_adjusted = bool(group["adjusted"].all())
        group = group.set_index("timestamp_utc").sort_index()
        market_open, _ = xnys_session_bounds(day)
        aggregated = group.resample(
            "15min",
            origin=market_open,
            label="left",
            closed="left",
        ).agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            transactions=("transactions", "sum"),
        )
        aggregated = aggregated.dropna(subset=["open", "high", "low", "close"]).reset_index()
        aggregated.insert(0, "security_id", security_id)
        aggregated.insert(1, "symbol_as_of_bar", symbol)
        aggregated["session"] = "regular"
        aggregated["provider"] = "Massive"
        aggregated["feed"] = "US_STOCKS_SIP_AGGREGATES_DERIVED_15M"
        aggregated["adjusted"] = is_adjusted
        outputs.append(aggregated)
    return pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame()


def aggregate_regular_1d(minutes: pd.DataFrame) -> pd.DataFrame:
    """Build one unadjusted daily OHLCV row from each regular XNYS session."""

    if minutes.empty:
        return pd.DataFrame()
    regular = minutes.loc[minutes["session"] == "regular"].copy()
    if regular.empty:
        return pd.DataFrame()
    regular["session_date"] = regular["timestamp_utc"].dt.tz_convert("America/New_York").dt.date
    daily = regular.groupby(
        ["security_id", "symbol_as_of_bar", "session_date"], as_index=False, sort=True
    ).agg(
        timestamp_utc=("timestamp_utc", "first"),
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        transactions=("transactions", "sum"),
        minute_rows=("timestamp_utc", "size"),
    )
    daily["provider"] = "Massive"
    daily["feed"] = "US_STOCKS_SIP_AGGREGATES_DERIVED_1D"
    daily["adjusted"] = bool(regular["adjusted"].all())
    return daily


def apply_split_adjustments(
    bars: pd.DataFrame,
    splits: pd.DataFrame,
) -> pd.DataFrame:
    """Back-adjust bars for explicit split records, preserving an audit factor.

    Splits require ``security_id``, ``execution_date``, ``split_from`` and
    ``split_to``. Prices before the execution session are multiplied by
    split_from/split_to; volume is adjusted by the reciprocal.
    """

    adjusted = bars.copy()
    adjusted["split_adjustment_factor"] = 1.0
    if adjusted.empty:
        return adjusted
    if splits.empty:
        adjusted["adjusted"] = True
        return adjusted
    date_column = "session_date" if "session_date" in adjusted else "timestamp_utc"
    bar_dates = pd.to_datetime(adjusted[date_column], utc=True, errors="coerce").dt.date
    for split in splits.sort_values("execution_date").to_dict("records"):
        price_factor = float(split["split_from"]) / float(split["split_to"])
        if price_factor <= 0:
            raise ValueError("split ratio must be positive")
        mask = (adjusted["security_id"] == split["security_id"]) & (
            bar_dates < pd.Timestamp(split["execution_date"]).date()
        )
        adjusted.loc[mask, ["open", "high", "low", "close"]] *= price_factor
        if "vwap" in adjusted:
            adjusted.loc[mask, "vwap"] = pd.to_numeric(adjusted.loc[mask, "vwap"], errors="coerce") * price_factor
        adjusted.loc[mask, "volume"] /= price_factor
        adjusted.loc[mask, "split_adjustment_factor"] *= price_factor
    adjusted["adjusted"] = True
    return adjusted


def audit_canonical_minutes(
    frame: pd.DataFrame,
    *,
    strict_session_minutes: bool = False,
) -> dict[str, Any]:
    if frame.empty:
        return {"status": "FAIL", "reason": "NO_ROWS", "rows": 0}
    duplicate_count = int(
        frame.duplicated(subset=["security_id", "timestamp_utc"], keep=False).sum()
    )
    invalid_ohlc = int(
        (
            (frame["high"] < frame[["open", "close", "low"]].max(axis=1))
            | (frame["low"] > frame[["open", "close", "high"]].min(axis=1))
        ).sum()
    )
    negative_volume = int((frame["volume"] < 0).sum())
    session_counts = {str(key): int(value) for key, value in frame["session"].value_counts().items()}
    regular = frame.loc[frame["session"] == "regular"].copy()
    regular["session_date"] = regular["timestamp_utc"].dt.tz_convert("America/New_York").dt.date.astype(str)
    minute_count_violations: list[dict[str, Any]] = []
    for (security_id, day), count in regular.groupby(["security_id", "session_date"]).size().items():
        expected = expected_regular_minutes(day)
        if int(count) != expected:
            minute_count_violations.append(
                {"security_id": str(security_id), "session_date": str(day), "actual": int(count), "expected": expected}
            )
    passed = duplicate_count == 0 and invalid_ohlc == 0 and negative_volume == 0
    if strict_session_minutes:
        passed = passed and not minute_count_violations
    return {
        "status": "PASS" if passed else "FAIL",
        "rows": int(len(frame)),
        "symbols": int(frame["security_id"].nunique()),
        "duplicate_keys": duplicate_count,
        "invalid_ohlc_rows": invalid_ohlc,
        "negative_volume_rows": negative_volume,
        "session_minute_count_violation_count": len(minute_count_violations),
        "session_minute_count_violations": minute_count_violations,
        "strict_session_minutes": strict_session_minutes,
        "session_counts": session_counts,
        "start_utc": frame["timestamp_utc"].min().isoformat(),
        "end_utc": frame["timestamp_utc"].max().isoformat(),
    }
