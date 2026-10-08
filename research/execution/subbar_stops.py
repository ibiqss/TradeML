"""Explicit delayed 5m stop model, NOT observed stop-market execution.

Mark OHLC locates the first crossing interval, not its tick or the traded price.
An opening mark breach executes at the paired traded open; an intrabar breach
executes at that interval's traded close. No interpolation of mark to trade,
guaranteed trigger-price fill, forward subbar, or inferred historical receipt.
"""
from __future__ import annotations

import math
import pandas as pd

MODEL = "mark_cross_first_5m_close_diagnostic_v1"
SOURCE = "research/execution/subbar_stops.py"
COLUMNS = ["open", "high", "low", "close"]
INTERVAL = pd.Timedelta(minutes=5)


def validate_subbars(subbars, frames, marks):
    if not isinstance(subbars, dict) or set(subbars) != set(frames):
        raise ValueError("5m stops require exact symbol coverage of mark AND traded subbars")
    result = {}
    for symbol, frame in frames.items():
        pair = subbars[symbol]
        if not isinstance(pair, dict) or set(pair) != {"trade", "mark"}:
            raise ValueError("5m stops require distinct trade/mark OHLC inputs")
        expected = pd.date_range(frame.index[0], frame.index[-1] + pd.Timedelta(minutes=55), freq=INTERVAL)
        result[symbol] = {}
        for name, hourly in (("trade", frame), ("mark", marks[symbol])):
            table = pair[name]
            if (not isinstance(table, pd.DataFrame) or set(table.columns) != set(COLUMNS)
                    or not isinstance(table.index, pd.DatetimeIndex) or table.index.tz is None
                    or any(t.utcoffset().total_seconds() != 0 for t in table.index)
                    or not table.index.equals(expected)):
                raise ValueError("5m stop inputs must be UTC, aligned, complete and unique")
            if any(not pd.api.types.is_numeric_dtype(table[c]) or pd.api.types.is_bool_dtype(table[c]) for c in COLUMNS):
                raise ValueError("5m OHLC must be numeric, not boolean")
            if (not all(math.isfinite(float(x)) and x > 0 for x in table[COLUMNS].to_numpy().flat)
                    or (table.high < table[["open", "close"]].max(axis=1)).any()
                    or (table.low > table[["open", "close"]].min(axis=1)).any()):
                raise ValueError("invalid 5m OHLC envelope")
            aggregate = table[COLUMNS].resample("h").agg(dict(open="first", high="max", low="min", close="last"))
            if not aggregate.index.equals(hourly.index) or any(
                    not math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-9)
                    for a, b in zip(aggregate[COLUMNS].to_numpy().flat, hourly[COLUMNS].to_numpy().flat, strict=True)):
                raise ValueError("5m snapshots contradict their registered hourly OHLC")
            result[symbol][name] = table[COLUMNS].copy(deep=True)
    return result


def first_stop(pair, opened, stop_price, *, long):
    """Input was validated once before broker execution; no mutable I/O here."""
    if type(long) is not bool or not math.isfinite(stop_price) or stop_price <= 0:
        raise ValueError("positive stop and explicit direction required")
    # Sorted exact UTC index was validated before execution: binary-indexed
    # slice, not an O(history) boolean scan for every held hourly bar.
    mark = pair["mark"].loc[opened:opened + pd.Timedelta(minutes=55)]
    for when, row in mark.iterrows():
        gap = row.open <= stop_price if long else row.open >= stop_price
        crossed = row.low <= stop_price if long else row.high >= stop_price
        if not crossed:
            continue
        trade = pair["trade"].loc[when]
        return dict(price=float(trade.open if gap else trade.close),
            fill_at=when if gap else when + INTERVAL, gap=bool(gap),
            trigger_interval_start=when.isoformat(), trigger_interval_end=(when + INTERVAL).isoformat(),
            price_basis="paired_trade_open" if gap else "paired_trade_close_delayed_5m_model")
    return None
