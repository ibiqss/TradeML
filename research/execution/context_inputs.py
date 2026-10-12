"""Captured context tables/collector proofs for the registered rule adapter.

No historical lab imports, network calls or inferred receipts. Both research
and runtime normalize the same provider envelope before point-in-time joins.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3

import numpy as np
import pandas as pd

from analysis.pipeline_contracts import canonical_hash
from research.features.market_context import SOURCES, utc, source_key


def bindings(program):
    return program.get("context", {})


def required_sources(program, symbols):
    return sorted({source_key(b, s)
                  for s in symbols for b in bindings(program).values()})


def input_ref(plan, kind, symbol):
    refs = [r for r in plan["inputs"] if r.get("input_kind") == kind and r.get("symbol") == symbol]
    if len(refs) != 1:
        raise ValueError(f"missing/ambiguous registered context input: {symbol}:{kind}")
    return refs[0]


def _availability_policies(program, symbols):
    """Resolve SELF before grouping; it never names a nontraded peer."""
    policies = {}
    for symbol in symbols:
        for binding in bindings(program).values():
            key = source_key(binding, symbol)
            value = (binding["availability"], binding["diagnostic_delay_seconds"])
            if key in policies and policies[key] != value:
                raise ValueError("one source cannot have conflicting availability policies")
            policies[key] = value
    return policies


def validate_context_inputs(program, plan):
    policies = _availability_policies(program, plan["scope"]["symbols"])
    for (kind, symbol, column), policy in policies.items():
        ref = input_ref(plan, kind, symbol)
        if policy[0] == "observed":
            proof = ref.get("context_receipt_artifact")
            if not isinstance(proof, dict) or set(proof) != {"path", "sha256"}:
                raise ValueError("observed context requires an exact registered collector SQLite proof")
            matches = [r for r in plan["inputs"] if r.get("input_kind") == "observed_market_context"
                       and r.get("path") == proof["path"] and r.get("sha256") == proof["sha256"]]
            if len(matches) != 1:
                raise ValueError("context receipt snapshot is not separately registered")


def capture_records(raw):
    if not raw.startswith(b"SQLite format 3\x00"):
        raise ValueError("actual market collector SQLite required; metadata is not receipt proof")
    db = sqlite3.connect(":memory:")
    try:
        db.deserialize(raw)
        shape = db.execute("SELECT type,sql FROM sqlite_master WHERE name='market_evidence'").fetchone()
        if shape is None or shape[0] != "table" or "VIRTUAL" in shape[1].upper():
            raise ValueError("concrete market_evidence collector table required")
        return db.execute("SELECT kind,symbol,event_time,first_received_at,payload FROM market_evidence").fetchall()
    except sqlite3.DatabaseError as exc:
        raise ValueError("invalid context collector snapshot") from exc
    finally:
        db.close()


def normalized_records(records, kind, symbol, column):
    interval, _, collector_kind, _ = SOURCES[kind]
    rows = []
    for source_kind, source_symbol, event, received, encoded in records:
        if source_kind != collector_kind or source_symbol != symbol + "USDT": continue
        opened, available = utc(event), utc(received)
        observed = opened + pd.Timedelta(seconds=interval)
        if available < observed: raise ValueError("context collector receipt precedes completed observation")
        payload = json.loads(encoded)
        if not isinstance(payload, dict) or any(payload.get(k, symbol+"USDT") != symbol+"USDT" for k in ("symbol", "s")):
            raise ValueError("context collector envelope identity mismatch")
        if "bar_open" in payload and utc(payload["bar_open"]) != opened:
            raise ValueError("context collector interval identity mismatch")
        if "bar_close" in payload and utc(payload["bar_close"]) != observed:
            raise ValueError("context collector close identity mismatch")
        provider_column = {"sum_open_interest":"open_interest", "sum_open_interest_value":"notional"}.get(column,column) if kind == "open_interest_5m" else column
        value = payload.get(provider_column, float("nan"))
        if not complete_observation(kind,payload): value = float("nan")
        if kind == "bookdepth_1h" and (payload.get("book_snapshot_count", 0) <= 0 or payload.get("book_max_gap_seconds", float("inf")) > 60):
            value = float("nan")
        rows.append(dict(observed_at=observed, available_at=available, value=value,
                         source_hash=hashlib.sha256(encoded.encode("utf-8")).hexdigest(), proven=True))
    return pd.DataFrame(sorted(rows, key=lambda r: r["observed_at"]),
                        columns=["observed_at", "available_at", "value", "source_hash", "proven"])


def complete_observation(kind, row):
    if kind in {"ohlcv_1h", "spot_ohlcv_1h", "mark_price_1h", "index_price_1h"}:
        prices = [row.get(k) for k in ("open","high","low","close")]
        if any(isinstance(v,bool) or not pd.api.types.is_number(v) or not math.isfinite(v) or v <= 0 for v in prices): return False
        opened, high, low, closed = prices
        if high < max(opened,low,closed) or low > min(opened,high,closed): return False
        if kind in {"ohlcv_1h","spot_ohlcv_1h"}:
            volume = row.get("volume")
            if isinstance(volume,bool) or not pd.api.types.is_number(volume) or not math.isfinite(volume) or volume < 0: return False
    if kind in {"aggtrades_1h","spot_aggtrades_1h"} and "coverage_verified" in row:
        if not isinstance(row["coverage_verified"], (bool,np.bool_)) or not bool(row["coverage_verified"]): return False
    return True


def load_context_sources(program, plan, inputs, table_loader):
    validate_context_inputs(program, plan)
    policies = _availability_policies(program, plan["scope"]["symbols"])
    sources = {}
    for kind, symbol, column in required_sources(program, plan["scope"]["symbols"]):
        ref = input_ref(plan, kind, symbol)
        table = table_loader(inputs, ref, plan)
        if column not in table or not pd.api.types.is_numeric_dtype(table[column]) or pd.api.types.is_bool_dtype(table[column]):
            raise ValueError("declared context column must exist and be numeric: " + column)
        interval = SOURCES[kind][0]
        proof = ref.get("context_receipt_artifact")
        captured = None
        if proof is not None:
            match = next((r for r in plan["inputs"] if r.get("input_kind") == "observed_market_context"
                          and r.get("path") == proof.get("path") and r.get("sha256") == proof.get("sha256")), None)
            if match is None: raise ValueError("unregistered context collector proof")
            captured = normalized_records(capture_records(inputs.require(match).verified_bytes), kind, symbol, column)
            captured = captured.set_index("observed_at", drop=False)
            if not captured.index.is_unique: raise ValueError("duplicate collector context observation")
        _, diagnostic_delay = policies[(kind, symbol, column)]
        if captured is None:
            sources[(kind, symbol, column)] = _diagnostic_rows(kind, symbol, column, ref, table, diagnostic_delay)
            continue
        rows = []
        for opened, row in table.iterrows():
            observed = opened + pd.Timedelta(seconds=interval)
            value = row[column]
            if not complete_observation(kind,row): value = float("nan")
            item = dict(observed_at=observed, available_at=observed + pd.Timedelta(seconds=diagnostic_delay),
                        value=value, source_hash=canonical_hash(dict(artifact_sha256=ref["sha256"], symbol=symbol,
                            kind=kind, column=column, observed_at=observed.isoformat())), proven=False)
            if captured is not None:
                if observed not in captured.index:
                    raise ValueError("collector context does not attest every source row")
                source = captured.loc[observed]
                equal = (pd.isna(value) and pd.isna(source.value)) or (not isinstance(source.value, bool) and value == source.value)
                if not equal: raise ValueError("context content differs from its collector receipt proof")
                item = source.to_dict()
            if kind == "bookdepth_1h" and (row.get("book_snapshot_count", 0) <= 0 or row.get("book_max_gap_seconds", float("inf")) > 60):
                item["value"] = float("nan")
            rows.append(item)
        sources[(kind, symbol, column)] = pd.DataFrame(rows, columns=["observed_at", "available_at", "value", "source_hash", "proven"])
    return sources


def serialize_sources(sources):
    """JSON-safe envelopes retained verbatim in durable observer facts."""
    result = []
    for key, table in sorted(sources.items()):
        observed, available = _aware_utc(table["observed_at"]), _aware_utc(table["available_at"])
        values = [None if pd.isna(v) else float(v) for v in table["value"].to_numpy(dtype=object)]
        rows = [dict(observed_at=o, available_at=a, value=v, source_hash=h, proven=bool(p)) for o, a, v, h, p in
                zip(_iso_list(observed), _iso_list(available), values, table["source_hash"].tolist(), table["proven"].tolist())]
        result.append(dict(key=list(key), observations=rows))
    return result


PRICE_KINDS = frozenset({"ohlcv_1h", "spot_ohlcv_1h", "mark_price_1h", "index_price_1h"})


def _aware_utc(values):
    index = pd.DatetimeIndex(values)
    if index.tz is None or index.isna().any():
        raise ValueError("context clocks must be explicitly timezone aware")
    return index.tz_convert("UTC")


_ISO_LISTS = {}  # exact instants -> their ISO texts (each context column of one table shares one clock)


def _iso_list(index):
    """Timestamp.isoformat() for every instant (whole seconds take the vectorised path); callers only read it."""
    index = index.as_unit("ns")  # asi8 below is read as epoch nanoseconds
    ns = index.asi8
    key = (str(index.tz), hashlib.sha256(np.ascontiguousarray(ns).tobytes()).hexdigest())
    cached = _ISO_LISTS.get(key)
    if cached is not None:
        return cached
    if (ns % 10**9 == 0).all():
        texts = [text + "+00:00" for text in np.datetime_as_string(ns.astype("datetime64[ns]"), unit="s").tolist()]
    else:
        texts = [stamp.isoformat() for stamp in index]
    if len(_ISO_LISTS) >= 8:
        _ISO_LISTS.clear()
    _ISO_LISTS[key] = texts
    return texts


def _finite(series):
    if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
        return pd.Series(False, index=series.index)
    return pd.Series(np.isfinite(series.to_numpy(dtype=float)), index=series.index)


def _complete_mask(kind, table):
    """complete_observation(kind, row) for every row of a numeric source table at once."""
    ok = pd.Series(True, index=table.index)
    if kind in PRICE_KINDS:
        if not {"open", "high", "low", "close"} <= set(table):
            return pd.Series(False, index=table.index)
        o, h, l, c = (table[k] for k in ("open", "high", "low", "close"))
        for value in (o, h, l, c):
            ok &= _finite(value) & (value > 0)
        ok &= ~(h < pd.concat([o, l, c], axis=1).max(axis=1)) & ~(l > pd.concat([o, h, c], axis=1).min(axis=1))
        if kind in {"ohlcv_1h", "spot_ohlcv_1h"}:
            volume = table["volume"] if "volume" in table else pd.Series(np.nan, index=table.index)
            ok &= _finite(volume) & (volume >= 0)
    if kind in {"aggtrades_1h", "spot_aggtrades_1h"} and "coverage_verified" in table:
        ok &= table["coverage_verified"].map(lambda v: isinstance(v, (bool, np.bool_)) and bool(v))
    return ok.fillna(False).astype(bool)


def _diagnostic_rows(kind, symbol, column, ref, table, delay):
    """Row-identical to the per-row diagnostic envelope loop, built column-wise."""
    observed = pd.DatetimeIndex(table.index).tz_convert("UTC") + pd.Timedelta(seconds=SOURCES[kind][0])
    available = observed + pd.Timedelta(seconds=delay)
    value = table[column].where(_complete_mask(kind, table), np.nan)
    if kind == "bookdepth_1h":
        count = table["book_snapshot_count"] if "book_snapshot_count" in table else pd.Series(0, index=table.index)
        widest = table["book_max_gap_seconds"] if "book_max_gap_seconds" in table else pd.Series(np.inf, index=table.index)
        value = value.where(~((count <= 0) | (widest > 60)), np.nan)
    marker = "\u0000OBSERVED\u0000"
    template = json.dumps(dict(artifact_sha256=ref["sha256"], symbol=symbol, kind=kind, column=column, observed_at=marker),
                          ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"), allow_nan=False)
    head, tail = template.split(json.dumps(marker, ensure_ascii=False))
    # canonical_hash(dict(artifact_sha256, symbol, kind, column, observed_at)) with only observed_at varying.
    hashes = [hashlib.sha256(f'{head}"{iso}"{tail}'.encode("utf-8")).hexdigest() for iso in _iso_list(observed)]
    return pd.DataFrame(dict(observed_at=observed, available_at=available, value=value.to_numpy(), source_hash=hashes, proven=False),
                        columns=["observed_at", "available_at", "value", "source_hash", "proven"])


def deserialize_sources(records):
    result = {}
    for source in records:
        key = tuple(source["key"])
        if key in result: raise ValueError("duplicate persisted context source")
        result[key] = pd.DataFrame([{**row, "value": float("nan") if row["value"] is None else row["value"]}
            for row in source["observations"]], columns=["observed_at", "available_at", "value", "source_hash", "proven"])
    return result


def attach_context(program, raw, clocks, sources):
    from research.features.market_context import join_context
    if set(sources) != set(required_sources(program, raw)):
        raise ValueError("context requires the exact registered source/peer roster")
    return {symbol: join_context(bindings(program), symbol, frame, clocks[symbol], sources) for symbol, frame in raw.items()}
