# -*- coding: utf-8 -*-
"""Property-based look-ahead checks for custom signal builders.

The backtest engine enforces the fill contract at execution time.  This module
adds a separate test for custom feature/signal code: mutate only candles after
a cutoff and verify that signals up to the cutoff do not change.  It is a
diagnostic helper, not a substitute for the ledger and validation gates.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd


def _normalise_output(output: Any, index: pd.Index) -> pd.Series | pd.DataFrame:
    if isinstance(output, (pd.Series, pd.DataFrame)):
        value = output.reindex(index)
        if isinstance(value, pd.Series):
            return value.rename("signal")
        return value.sort_index(axis=1)
    raise TypeError("signal_builder must return a pandas Series or DataFrame")


def _changed_rows(base: pd.Series | pd.DataFrame, mutated: pd.Series | pd.DataFrame, prefix: pd.Index) -> list[str]:
    left = base.reindex(prefix)
    right = mutated.reindex(prefix)
    if isinstance(left, pd.Series):
        different = left.ne(right) & ~(left.isna() & right.isna())
    else:
        different_cells = left.ne(right) & ~(left.isna() & right.isna())
        different = different_cells.any(axis=1)
    return [str(value) for value in prefix[different.to_numpy(dtype=bool)]]


def audit_signal_causality(
    frame: pd.DataFrame,
    signal_builder: Callable[[pd.DataFrame], pd.Series | pd.DataFrame],
    cutoff: Any,
    *,
    price_columns: tuple[str, ...] = ("open", "high", "low", "close"),
    volume_columns: tuple[str, ...] = ("volume", "quote_volume"),
) -> dict[str, Any]:
    """Check that a custom signal builder is causal through ``cutoff``.

    The future portion is changed by a large, internally consistent price
    scaling and volume scaling.  Signals at or before the cutoff must remain
    identical.  The builder is called on copies so this helper cannot mutate a
    caller's research frame.
    """

    if not isinstance(frame.index, pd.Index) or not frame.index.is_monotonic_increasing:
        raise ValueError("frame index must be a monotonic increasing pandas index")
    cutoff_value = pd.Timestamp(cutoff) if isinstance(frame.index, pd.DatetimeIndex) else cutoff
    if cutoff_value not in frame.index:
        raise ValueError("cutoff must be present in frame.index")

    prefix = frame.index[frame.index <= cutoff_value]
    future = frame.index[frame.index > cutoff_value]
    if len(future) == 0:
        return {
            "status": "WARN",
            "reason": "NO_FUTURE_ROWS_AFTER_CUTOFF",
            "cutoff": str(cutoff_value),
            "prefix_rows": int(len(prefix)),
            "future_rows": 0,
            "changed_rows": [],
        }

    baseline = _normalise_output(signal_builder(frame.copy(deep=True)), frame.index)
    mutated_frame = frame.copy(deep=True)

    available_price = [column for column in price_columns if column in mutated_frame.columns]
    if available_price:
        # Scaling all OHLC fields preserves high/low/open/close ordering while
        # making accidental future reads unmistakable.
        mutated_frame.loc[future, available_price] = (
            mutated_frame.loc[future, available_price].astype(float) * 3.0
        )
    available_volume = [column for column in volume_columns if column in mutated_frame.columns]
    if available_volume:
        mutated_frame.loc[future, available_volume] = (
            mutated_frame.loc[future, available_volume].astype(float) * 7.0
        )

    mutated = _normalise_output(signal_builder(mutated_frame), frame.index)
    changed = _changed_rows(baseline, mutated, prefix)
    return {
        "status": "PASS" if not changed else "FAIL",
        "reason": "NO_LOOKAHEAD_DETECTED" if not changed else "SIGNALS_CHANGED_AFTER_FUTURE_MUTATION",
        "cutoff": str(cutoff_value),
        "prefix_rows": int(len(prefix)),
        "future_rows": int(len(future)),
        "changed_rows": changed,
        "mutated_columns": available_price + available_volume,
    }


__all__ = ["audit_signal_causality"]
