"""Jointly transport context observations/receipts on the locked MC calendar.

Rules are recomputed, never sampled signal masks. Peer price scale follows
the peer asset, not the coin receiving its context.
"""
import math

import pandas as pd
from analysis.pipeline_contracts import canonical_hash
from research.features.market_context import SOURCES, utc


def block_context_sources(sources, source_clock, target_clock, starts, block, scales, *, warmup_hours=24):
    if type(warmup_hours) is not int or not 24 <= warmup_hours <= 10000:
        raise ValueError("bounded context warmup required")
    for symbol in {key[1] for key in sources}:
        factors = scales.get(symbol)
        if not isinstance(factors, (list, tuple)) or len(factors) != len(starts) or any(
            isinstance(v, bool) or not pd.api.types.is_number(v) or not math.isfinite(v) or v <= 0 for v in factors
        ):
            raise ValueError(f"NON_COMPARABLE: {symbol} requires a valid joint-block peer price scale")
    result = {}
    for key, table in sources.items():
        kind, symbol, column = key
        interval = pd.Timedelta(seconds=SOURCES[kind][0])
        rows = list(table.itertuples(index=False))
        opened = pd.DatetimeIndex([utc(r.observed_at)-interval for r in rows])
        moved, used = [], 0
        for block_i, start in enumerate(starts):
            count = min(block, len(target_clock)-used)
            origin, destination = source_clock[start], target_clock[used]
            left = origin if used else origin-pd.Timedelta(hours=warmup_hours)
            selected = range(opened.searchsorted(left), opened.searchsorted(origin+pd.Timedelta(hours=count)))
            factor = scales[symbol][block_i]
            monetary = column in {"open", "high", "low", "close", "mark_price", "notional", "sum_open_interest_value"}
            monetary |= "quote" in column or "notional" in column
            if kind == "premium_index_1h": monetary = False
            for i in selected:
                row = rows[i]
                observation, receipt = destination+(utc(row.observed_at)-origin), destination+(utc(row.available_at)-origin)
                value = row.value * factor if monetary and pd.notna(row.value) else row.value
                moved.append(dict(observed_at=observation, available_at=receipt, value=value, proven=bool(row.proven),
                    source_hash=canonical_hash(dict(original_source_hash=row.source_hash, block_index=block_i,
                        observed_at=observation.isoformat(), available_at=receipt.isoformat(), scale=factor))))
            used += count
        result[key] = pd.DataFrame(moved, columns=table.columns)
    return result
