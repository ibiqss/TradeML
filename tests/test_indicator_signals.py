# -*- coding: utf-8 -*-
"""Indicator signal causality tests."""

from __future__ import annotations

import pytest
import sys

pytestmark = pytest.mark.unit
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from ml.indicator_signals import signal_fvg


def _build_fvg_fixture() -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    idx = pd.date_range("2026-01-01", periods=10, freq="15min")

    open_ = pd.Series(
        [100.0, 100.0, 99.0, 101.0, 103.0, 103.0, 101.0, 100.0, 99.8, 100.2],
        index=idx,
    )
    high = pd.Series(
        [101.0, 101.0, 100.0, 102.0, 104.0, 103.5, 102.0, 100.5, 100.4, 101.0],
        index=idx,
    )
    low = pd.Series(
        [99.0, 99.5, 98.0, 100.8, 103.0, 102.6, 100.0, 99.4, 99.0, 99.8],
        index=idx,
    )
    close = pd.Series(
        [100.5, 100.3, 99.5, 101.5, 103.4, 103.0, 101.8, 99.8, 99.4, 100.6],
        index=idx,
    )
    return open_, high, low, close


def test_fvg_fires_on_fill_bar_not_past_bar() -> None:
    open_, high, low, close = _build_fvg_fixture()

    long_sig, short_sig = signal_fvg(open_, high, low, close, period=4)

    # Gap is formed before 01:30, fill happens at 01:30.
    assert not bool(long_sig.iloc[4])
    assert not bool(long_sig.iloc[5])
    assert bool(long_sig.iloc[6])
    assert not bool(short_sig.any())


def test_fvg_prefix_parity_no_lookahead() -> None:
    open_, high, low, close = _build_fvg_fixture()

    full_long, full_short = signal_fvg(open_, high, low, close, period=4)

    for i in range(2, len(close)):
        part_long, part_short = signal_fvg(
            open_.iloc[: i + 1],
            high.iloc[: i + 1],
            low.iloc[: i + 1],
            close.iloc[: i + 1],
            period=4,
        )
        assert bool(full_long.iloc[i]) == bool(part_long.iloc[-1])
        assert bool(full_short.iloc[i]) == bool(part_short.iloc[-1])
