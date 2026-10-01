# -*- coding: utf-8 -*-
"""Shared time-window policy for research-only alpha discovery."""

from __future__ import annotations

from typing import Mapping

import pandas as pd


PRIMARY_LOOKBACK_DAYS = 730


def _naive_timestamp(value: str | pd.Timestamp | None) -> pd.Timestamp | None:
    if value is None:
        return None
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp


def resolve_research_window(
    frames: Mapping[str, pd.DataFrame],
    *,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    lookback_days: int | None = PRIMARY_LOOKBACK_DAYS,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Slice frames to one common, causal research window.

    Feature construction is expected to happen before this function so
    rolling features retain their warm-up history without allowing future rows
    into the selected sample. ``lookback_days=None`` explicitly requests a
    full-history diagnostic.
    """

    non_empty = {symbol: frame for symbol, frame in frames.items() if not frame.empty}
    if not non_empty:
        return {}, {
            "mode": "empty",
            "lookback_days": lookback_days,
            "start": None,
            "end": None,
        }

    common_end = min(pd.Timestamp(frame.index.max()) for frame in non_empty.values())
    requested_end = _naive_timestamp(end)
    resolved_end = min(common_end, requested_end) if requested_end is not None else common_end

    requested_start = _naive_timestamp(start)
    if requested_start is not None:
        resolved_start = requested_start
        mode = "explicit_start_end" if requested_end is not None else "explicit_start_common_end"
    elif lookback_days is None:
        resolved_start = min(pd.Timestamp(frame.index.min()) for frame in non_empty.values())
        mode = "full_history_explicit"
    else:
        if lookback_days <= 0:
            raise ValueError("lookback_days must be positive or None")
        resolved_start = resolved_end - pd.Timedelta(days=int(lookback_days))
        mode = "rolling_common_window"

    sliced: dict[str, pd.DataFrame] = {}
    for symbol, frame in non_empty.items():
        index = pd.to_datetime(frame.index, errors="coerce")
        mask = (index >= resolved_start) & (index <= resolved_end)
        sliced[symbol] = frame.loc[mask].copy()

    metadata: dict[str, object] = {
        "mode": mode,
        "lookback_days": lookback_days,
        "requested_start": requested_start,
        "requested_end": requested_end,
        "start": resolved_start,
        "end": resolved_end,
        "common_end_before_slice": common_end,
        "rows": {symbol: int(len(frame)) for symbol, frame in sliced.items()},
    }
    return sliced, metadata
