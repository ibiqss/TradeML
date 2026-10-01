# -*- coding: utf-8 -*-
"""Independent minimal reference for fixed 5m LONG-leg execution.

This module intentionally does not import :mod:`lifecycle_contract`.  It is a
small audit implementation for the non-managed fixed horizon/stop branch.  It
exists to catch accidental changes in stop priority, gap fills or next-open
max-time semantics before an overlay is considered for shadow observation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def replay_fixed_long_reference(
    frame: pd.DataFrame,
    *,
    entry_index: int,
    horizon_bars: int,
    hard_stop_bps: float,
    fees_bps: float,
    slippage_bps: float = 0.0,
    forced_exit_index: int | None = None,
    forced_exit_price: float | None = None,
    forced_exit_reason: str = "PARENT_EXIT",
) -> dict[str, Any]:
    """Direct-loop reference for a fixed-horizon LONG leg.

    Discretionary max-time exit uses next open.  A stop gap at that open takes
    priority.  If a parent closes earlier, the add's own stop still takes
    priority within the parent-close candle.
    """

    for name in ("open", "high", "low", "close"):
        if name not in frame.columns:
            raise ValueError(f"missing {name}")
    opening = pd.to_numeric(frame["open"], errors="raise").to_numpy(dtype=float)
    low = pd.to_numeric(frame["low"], errors="raise").to_numpy(dtype=float)
    if entry_index < 0 or entry_index >= len(frame):
        raise ValueError("invalid entry")
    deadline = entry_index + int(horizon_bars) - 1
    if deadline + 1 >= len(frame):
        raise ValueError("insufficient next-open coverage")
    if forced_exit_index is not None and (forced_exit_index < entry_index or forced_exit_index >= len(frame)):
        raise ValueError("invalid forced exit")
    entry = float(opening[entry_index])
    stop = entry * (1.0 - float(hard_stop_bps) / 10000.0)
    terminal = min(deadline, forced_exit_index) if forced_exit_index is not None else deadline
    for index in range(entry_index, terminal + 1):
        if opening[index] <= stop:
            exit_price, reason = float(opening[index]), "HARD_STOP_GAP"
            break
        if forced_exit_index is not None and index == forced_exit_index:
            if low[index] <= stop:
                exit_price, reason = float(stop), "HARD_STOP"
            else:
                if forced_exit_price is None:
                    raise ValueError("forced exit price required")
                exit_price, reason = float(forced_exit_price), forced_exit_reason
            break
        if low[index] <= stop:
            exit_price, reason = float(stop), "HARD_STOP"
            break
    else:
        next_index = deadline + 1
        if opening[next_index] <= stop:
            exit_price, reason = float(opening[next_index]), "HARD_STOP_GAP"
        else:
            exit_price, reason = float(opening[next_index]), "MAX_TIME"
        index = next_index
    gross = (exit_price / entry - 1.0) * 10000.0
    return {
        "entry_index": int(entry_index),
        "exit_index": int(index),
        "exit_price": float(exit_price),
        "exit_reason": reason,
        "gross_return_bps": float(gross),
        "net_return_bps": float(gross - float(fees_bps) - float(slippage_bps)),
    }
