"""Explicit delayed 5m stop model, NOT observed stop-market execution.

Mark OHLC locates the first crossing interval, not its tick or the traded price.
An opening mark breach executes at the paired traded open; an intrabar breach
executes at that interval's traded close. No interpolation of mark to trade,
guaranteed trigger-price fill, forward subbar, or inferred historical receipt.
"""
from __future__ import annotations

import math
import weakref

import numpy as np
import pandas as pd

MODEL = "mark_cross_first_5m_close_diagnostic_v1"
SOURCE = "research/execution/subbar_stops.py"
COLUMNS = ["open", "high", "low", "close"]
INTERVAL = pd.Timedelta(minutes=5)


def _zero_utc_offsets(index):
    """Vectorized ``all(t.utcoffset() == 0 for t in index)``: wall clock equals the UTC instant."""
    return bool((index.tz_localize(None) == index.tz_convert("UTC").tz_localize(None)).all())


def _all_close(a, b, rel_tol=1e-10, abs_tol=1e-9):
    """Element-wise ``math.isclose`` (same symmetric tolerance, inf/nan semantics); shapes must match like strict zip."""
    if a.size != b.size:
        raise ValueError("5m snapshots contradict their registered hourly OHLC")
    a, b = a.ravel(), b.ravel()
    with np.errstate(invalid="ignore", over="ignore"):
        tolerance = np.maximum(rel_tol * np.maximum(np.abs(a), np.abs(b)), abs_tol)
        close = (a == b) | (np.isfinite(a) & np.isfinite(b) & (np.abs(a - b) <= tolerance))
    return bool(close.all())


_VALIDATED = {}  # content fingerprint -> validated read-only copies (shared by every engine run on them)


def _fingerprint(subbars, frames, marks):
    """Exact identity of everything validate_subbars reads; None when a value is not plain numeric."""
    import hashlib
    digest = hashlib.sha256()
    try:
        for symbol in sorted(frames):
            for label, table in (("frame", frames[symbol]), ("mark", marks[symbol]),
                                 *((f"sub:{name}", subbars[symbol][name]) for name in sorted(subbars[symbol]))):
                columns = [c for c in COLUMNS if c in table.columns]
                digest.update(repr((symbol, label, str(table.index.dtype), list(table.columns),
                                    [str(table[c].dtype) for c in columns])).encode())
                digest.update(np.asarray(table.index.asi8).tobytes())
                for column in columns:
                    values = table[column].to_numpy()
                    if values.dtype == object:
                        return None
                    digest.update(np.ascontiguousarray(values).tobytes())
    except (AttributeError, KeyError, TypeError):
        return None  # malformed input: let the full validation produce its own error
    return digest.hexdigest()


def validate_subbars(subbars, frames, marks):
    """Validate (once per exact content) and return read-only copies of the 5m trade/mark tables."""
    plain = (isinstance(subbars, dict) and isinstance(frames, dict) and isinstance(marks, dict)
             and set(subbars) == set(frames) and all(isinstance(pair, dict) for pair in subbars.values()))
    key = _fingerprint(subbars, frames, marks) if plain else None
    if key is not None and key in _VALIDATED:
        return _VALIDATED[key]
    result = _validate_subbars(subbars, frames, marks)
    if key is not None:
        _VALIDATED.clear()  # one dataset per process at a time
        _VALIDATED[key] = result
    return result


def _validate_subbars(subbars, frames, marks):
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
                    or not _zero_utc_offsets(table.index)
                    or not table.index.equals(expected)):
                raise ValueError("5m stop inputs must be UTC, aligned, complete and unique")
            if any(not pd.api.types.is_numeric_dtype(table[c]) or pd.api.types.is_bool_dtype(table[c]) for c in COLUMNS):
                raise ValueError("5m OHLC must be numeric, not boolean")
            values = table[COLUMNS].to_numpy(dtype=float)
            if (not (np.isfinite(values).all() and (values > 0).all())
                    or (table.high < table[["open", "close"]].max(axis=1)).any()
                    or (table.low > table[["open", "close"]].min(axis=1)).any()):
                raise ValueError("invalid 5m OHLC envelope")
            aggregate = table[COLUMNS].resample("h").agg(dict(open="first", high="max", low="min", close="last"))
            if not aggregate.index.equals(hourly.index) or not _all_close(
                    aggregate[COLUMNS].to_numpy(dtype=float), hourly[COLUMNS].to_numpy(dtype=float)):
                raise ValueError("5m snapshots contradict their registered hourly OHLC")
            result[symbol][name] = table[COLUMNS].copy(deep=True)
    return result


def first_stop(pair, opened, stop_price, *, long):
    """Input was validated once before broker execution; no mutable I/O here."""
    if type(long) is not bool or not math.isfinite(stop_price) or stop_price <= 0:
        raise ValueError("positive stop and explicit direction required")
    # Sorted exact UTC index was validated before execution: binary-indexed
    # slice, not an O(history) boolean scan for every held hourly bar.
    mark, trade = _columns(pair["mark"]), _columns(pair["trade"])
    start = pd.Timestamp(opened).value
    end = start + 55 * 60 * 10**9
    if mark["grid"] is not None:
        # Regular 5m grid: the .loc[opened:opened+55min] bounds are arithmetic, and a
        # dozen scalar comparisons are cheaper than numpy calls (identical float compares).
        first, step, count = mark["grid"]
        lo = min(max(-((first - start) // step), 0), count)
        hi = min(max((end - first) // step + 1, 0), count)
        side = mark["low_list"] if long else mark["high_list"]
        j = next((p for p in range(lo, hi) if (side[p] <= stop_price if long else side[p] >= stop_price)), None)
        if j is None:
            return None
    else:
        lo = int(np.searchsorted(mark["ns"], start, side="left"))
        hi = int(np.searchsorted(mark["ns"], end, side="right"))  # .loc[opened:opened+55min]
        crossed = mark["low"][lo:hi] <= stop_price if long else mark["high"][lo:hi] >= stop_price
        hits = np.flatnonzero(crossed)
        if not len(hits):
            return None
        j = lo + int(hits[0])
    when = pair["mark"].index[j]
    gap = mark["open"][j] <= stop_price if long else mark["open"][j] >= stop_price
    k = int(np.searchsorted(trade["ns"], mark["ns"][j], side="left"))
    if k >= len(trade["ns"]) or trade["ns"][k] != mark["ns"][j]:
        raise KeyError(when)  # .loc[when] on the paired traded subbars
    return dict(price=float(trade["open"][k] if gap else trade["close"][k]),
        fill_at=when if gap else when + INTERVAL, gap=bool(gap),
        trigger_interval_start=when.isoformat(), trigger_interval_end=(when + INTERVAL).isoformat(),
        price_basis="paired_trade_open" if gap else "paired_trade_close_delayed_5m_model")


_COLUMNS = {}


def _columns(table):
    """Numpy views of a validated 5m table, built once per table object (never mutated after validation)."""
    entry = _COLUMNS.get(id(table))
    if entry is None or entry[0]() is not table:
        arrays = dict(ns=table.index.as_unit("ns").asi8, **{name: table[name].to_numpy(dtype=float) for name in COLUMNS})
        ns = arrays["ns"]
        regular = len(ns) > 1 and bool((np.diff(ns) == ns[1] - ns[0]).all()) and ns[1] > ns[0]
        arrays.update(grid=(int(ns[0]), int(ns[1] - ns[0]), len(ns)) if regular else None,
                      low_list=arrays["low"].tolist(), high_list=arrays["high"].tolist())
        key = id(table)
        entry = (weakref.ref(table, lambda _, key=key: _COLUMNS.pop(key, None)), arrays)  # dropped with its table
        _COLUMNS[key] = entry
    return entry[1]
