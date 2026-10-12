"""Preregistered, past-only market context. No I/O, discovery or admission.

Source timestamps label interval opens (bars) or observation instants
(snapshots). Availability is a separate clock, never a file modification time.
Missing/invalid newest observations invalidate the field; they are not skipped
in favour of an older favourable value. Source selection precedes value checks.
"""
from __future__ import annotations

import heapq
import math

import numpy as np
import pandas as pd

from research.features import price_regime


class _ShallowCopyDict(dict):
    """Frame metadata that pandas copies shallowly.

    pandas deep-copies ``DataFrame.attrs`` on nearly every operation; per-bar
    trace dictionaries made each feature step cost about a second. Copies keep
    their own top-level mapping (so a copy's key assignment never leaks back);
    the immutable per-bar records inside are shared.
    """

    def __deepcopy__(self, memo):
        return type(self)(self)

    def __copy__(self):
        return type(self)(self)


class _ShallowCopyList(list):
    def __deepcopy__(self, memo):
        return type(self)(self)

    def __copy__(self):
        return type(self)(self)

CONTEXT_SCHEMA = "registered_market_context_v1"
SYMBOLS = frozenset({"BTC", "ETH", "SOL"})
PRICE = {"open", "high", "low", "close"}
FLOW = {"agg_trade_count", "agg_trade_quote_volume", "agg_delta_quote_volume",
        "agg_max_trade_quote", "agg_large_buy_quote_10k", "agg_large_sell_quote_10k",
        "agg_large_buy_quote_50k", "agg_large_sell_quote_50k", "agg_trade_volume",
        "agg_taker_buy_volume", "agg_taker_buy_quote_volume", "agg_taker_sell_volume", "agg_taker_sell_quote_volume",
        "agg_delta_volume", "agg_delta_ratio", "agg_avg_trade_quote", "agg_buyer_maker_trade_ratio",
        "agg_large_trade_count_10k", "agg_large_delta_quote_10k", "agg_large_trade_count_50k", "agg_large_delta_quote_50k"}
METRICS = {"sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio",
           "sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio"}
# kind -> (information interval, expected cadence, collector kind, supported columns)
SOURCES = {
    "ohlcv_1h": (3600, 3600, "candle_1h", PRICE | {"volume"}),
    "spot_ohlcv_1h": (3600, 3600, "spot_candle_1h", PRICE | {"volume"}),
    "mark_price_1h": (3600, 3600, "mark_1h", PRICE),
    "index_price_1h": (3600, 3600, "index_1h", PRICE),
    "premium_index_1h": (3600, 3600, "premium_1h", PRICE | {"premium_index_open", "premium_index_high", "premium_index_low", "premium_index_close"}),
    # Historical metrics combine snapshots and period aggregates. The latter
    # may label a period START. Conservatively consume after its full 5m end.
    "metrics_5m": (300, 300, "metrics_5m", METRICS),
    "open_interest_5m": (0, 300, "oi", {"open_interest", "notional", "sum_open_interest", "sum_open_interest_value"}),
    "funding": (0, None, "funding", {"funding_rate", "mark_price"}),
    "aggtrades_1h": (3600, 3600, "flow_1h", FLOW),
    "spot_aggtrades_1h": (3600, 3600, "spot_flow_1h", FLOW),
}
DEPTH = {"book_snapshot_count", "book_max_gap_seconds"}
for _band in ("0_2", "1_0", "2_0", "5_0"):
    DEPTH.update(f"book_{side}_notional_{_band}_{stat}" for side in ("bid", "ask") for stat in ("first", "min", "mean", "last"))
    DEPTH.update(f"book_imbalance_{_band}_{stat}" for stat in ("mean", "last", "p10", "p90"))
    DEPTH.update(f"book_{stat}_{_band}" for stat in ("bid_depletion", "bid_replenishment", "ask_withdrawal"))
SOURCES["bookdepth_1h"] = (3600, 3600, "bookdepth_1h", DEPTH)
SOURCES[price_regime.KIND] = (3600, 3600, "candle_1h", set(price_regime.FIELDS))
V8_CANDLE_FIELDS = {"delta_ratio"}
SOURCES["ohlcv_1h"] = (3600,3600,"candle_1h",SOURCES["ohlcv_1h"][3] | V8_CANDLE_FIELDS)


def source_key(binding, symbol):
    """Derived context binds raw closes, never a user-supplied label table."""
    peer = symbol if binding["symbol"] == "SELF" else binding["symbol"]
    if binding["input_kind"] == price_regime.KIND:
        return "ohlcv_1h", peer, "close"
    return binding["input_kind"], peer, binding["column"]


def validate_bindings(bindings, fields, *, optional_inputs=False):
    if not isinstance(bindings, dict) or not 1 <= len(bindings) <= 32:
        raise ValueError("bounded nonempty context bindings required")
    if set(fields) != PRICE | {"volume"} | set(bindings):
        raise ValueError("every extra raw field requires exactly one context binding")
    for name, ref in bindings.items():
        if not isinstance(name, str) or not name.isidentifier() or name in PRICE | {"volume"}:
            raise ValueError("unique named context alias required")
        if not isinstance(ref, dict) or set(ref) != {"input_kind", "symbol", "column", "max_age_seconds",
                "availability", "diagnostic_delay_seconds"} | ({"required_for_decision"} if optional_inputs else set()):
            raise ValueError("exact context binding fields required")
        if optional_inputs and type(ref["required_for_decision"]) is not bool:
            raise ValueError("v3 context requires an explicit required/optional decision policy")
        kind = ref["input_kind"]
        if not isinstance(kind, str) or kind not in SOURCES or not isinstance(ref["column"], str) or ref["column"] not in SOURCES[kind][3]:
            raise ValueError("CAPABILITY_REQUIRED: unsupported market context kind/column")
        if kind == "ohlcv_1h" and ref["column"] in V8_CANDLE_FIELDS and not optional_inputs:
            raise ValueError("CAPABILITY_REQUIRED: canonical candle flow requires explicit program-v3 context")
        if not isinstance(ref["symbol"], str) or ref["symbol"] not in SYMBOLS | {"SELF"}:
            raise ValueError("context symbol must be BTC, ETH, SOL or SELF")
        for key in ("max_age_seconds", "diagnostic_delay_seconds"):
            if type(ref[key]) is not int or not (1 if key == "max_age_seconds" else 0) <= ref[key] <= 86400:
                raise ValueError("bounded explicit context age/delay required")
        if not isinstance(ref["availability"], str) or ref["availability"] not in {"observed", "diagnostic"}:
            raise ValueError("context availability must be observed or explicitly diagnostic")
        if ref["availability"] == "observed" and ref["diagnostic_delay_seconds"] != 0:
            raise ValueError("observed context cannot substitute assumed publication lag")


def utc(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("context clocks must be explicitly timezone aware")
    return stamp.tz_convert("UTC")


def valid_value(kind, column, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)) or not math.isfinite(value):
        return False
    if kind == price_regime.KIND:
        return value in {"direction_code": {-1, 0, 1}, "volatility_code": {0, 1},
                         "regime_code": set(range(6))}[column]
    if kind == "premium_index_1h" or column in {"funding_rate", "agg_delta_volume", "agg_delta_quote_volume", "agg_large_delta_quote_10k", "agg_large_delta_quote_50k"}:
        return True
    if column in {"agg_delta_ratio","delta_ratio"}: return -1 <= value <= 1
    if column == "agg_buyer_maker_trade_ratio": return 0 <= value <= 1
    if column.startswith("book_imbalance_"):
        return -1 <= value <= 1
    if column in PRICE | {"mark_price", "open_interest", "notional"} | METRICS:
        return value > 0
    return value >= 0


def validate_source(source):
    """Validate normalized observation envelopes, not signal/selection values."""
    if not isinstance(source, pd.DataFrame) or not {"observed_at", "available_at", "value", "source_hash", "proven"} <= set(source):
        raise ValueError("normalized context observations required")
    if len(source):
        observed, available = _utc_ns(source["observed_at"]), _utc_ns(source["available_at"])
        if (available < observed).any() or (np.diff(observed) <= 0).any():
            raise ValueError("unique ordered observations and post-observation receipt required")
        proven, hashes = source["proven"], source["source_hash"]
        proven_ok = proven.dtype == bool or proven.map(lambda v: type(v) in (bool, np.bool_)).all()
        hash_ok = hashes.map(lambda v: isinstance(v, str)).all() and hashes.astype(str).str.fullmatch(r"[0-9a-f]{64}").all()
        if not (proven_ok and hash_ok):
            raise ValueError("context requires actual provenance hash and explicit receipt status")
    return source


def _utc_ns(values):
    """Explicitly tz-aware instants as UTC epoch nanoseconds, converted once (no per-row Timestamp)."""
    try:
        index = pd.DatetimeIndex(values)
    except (TypeError, ValueError) as exc:
        raise ValueError("context clocks must be explicitly timezone aware") from exc
    if index.tz is None or index.isna().any():
        raise ValueError("context clocks must be explicitly timezone aware")
    return index.tz_convert("UTC").as_unit("ns").asi8


def join_context(bindings, symbol, frame, clock, sources):
    """As-of join by BOTH observation end and receipt, using an availability sweep.

The source preceding the newest row must be exactly one declared cadence away.
A missing interval therefore blocks its successor as well as stale rows. No
implicit resampling, neutral values, backfill or timestamp-only join.
"""
    if not clock.index.equals(frame.index):
        raise ValueError("context decision clocks must align exactly")
    out = frame.copy()
    records = {stamp.isoformat(): {} for stamp in frame.index}
    decision_clock = pd.Series([utc(v) for v in clock], index=clock.index).cummax()
    when_ns = pd.DatetimeIndex(decision_clock).as_unit("ns").asi8
    stamps = [stamp.isoformat() for stamp in frame.index]
    derived = {}
    for alias, binding in bindings.items():
        key = source_key(binding, symbol)
        if key not in sources:
            raise ValueError("missing registered context source: " + str(key))
        source = validate_source(sources[key])
        kind, column = binding["input_kind"], binding["column"]
        if kind == price_regime.KIND:
            if key not in derived:
                derived[key] = price_regime.numeric_regimes(source)
            source = price_regime.envelope(source, derived[key], column)
        n = len(source)
        observed_ns = _utc_ns(source["observed_at"]) if n else np.array([], dtype=np.int64)
        available_ns = _utc_ns(source["available_at"]) if n else np.array([], dtype=np.int64)
        raw_values = source["value"].to_numpy(dtype=object)
        hashes, proven = source["source_hash"].to_numpy(dtype=object), source["proven"].to_numpy(dtype=object)
        # Arrival order with ties by row. Observations are strictly ordered by
        # observation time (validated), so the newest ARRIVED observation is the
        # largest arrived row index: a running maximum over arrival order.
        arrivals = np.argsort(available_ns, kind="stable")
        newest = np.maximum.accumulate(arrivals) if n else arrivals
        arrived = np.searchsorted(available_ns[arrivals], when_ns, side="right")
        cadence = SOURCES[key[0]][1]
        gap = np.zeros(n, dtype=bool)
        if cadence is not None and n:
            step = cadence * 10**9
            gap = observed_ns % step != 0
            gap[1:] |= np.diff(observed_ns) != step
        max_age = pd.Timedelta(seconds=binding["max_age_seconds"]).value
        values, iso = [], {}
        for stamp, when, count in zip(stamps, when_ns, arrived):
            record = dict(status="MISSING_OR_NOT_YET_AVAILABLE", source_symbol=key[1], input_kind=kind, column=column)
            value = np.nan
            if count:
                i = int(newest[count - 1])
                if i not in iso:
                    iso[i] = (pd.Timestamp(int(observed_ns[i]), tz="UTC").isoformat(), pd.Timestamp(int(available_ns[i]), tz="UTC").isoformat())
                status = "STALE" if when - observed_ns[i] > max_age else "SOURCE_GAP" if gap[i] else (
                    "INVALID_VALUE" if not valid_value(kind, column, raw_values[i]) else
                    "UNPROVEN_RECEIPT" if binding["availability"] == "observed" and not proven[i] else "AVAILABLE")
                record.update(status=status, observed_at=iso[i][0], available_at=iso[i][1],
                              source_hash=hashes[i], proven=bool(proven[i]))
                if status == "AVAILABLE": value = float(raw_values[i])
            values.append(value)
            records[stamp][alias] = record
        out[alias] = values
    out.attrs["market_context"] = _ShallowCopyDict(records)
    out.attrs["context_binding"] = bindings
    out.attrs["context_symbol"] = symbol
    out.attrs["context_clock"] = _ShallowCopyList(v.isoformat() for v in decision_clock)
    return out


def context_summary(frames):
    result = {}
    for symbol, frame in frames.items():
        trace = frame.attrs.get("market_context", {})
        if not trace: continue
        counts = {}
        proven = True
        for row in trace.values():
            for field, record in row.items():
                counts.setdefault(field, {})[record["status"]] = counts.setdefault(field, {}).get(record["status"], 0) + 1
                proven &= record.get("proven", False) and record["status"] == "AVAILABLE"
        result[symbol] = dict(status="OBSERVED" if proven else "NOT_VALIDATED", decisions=len(trace), fields=counts)
    return result
