"""f1_marketwide (plan analysis/reports/f1_marketwide_20261119/PLAN_f1_marketwide.md): per-market aggregation, past-only percentile."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_marketwide as mw  # noqa: E402


def test_day_stats_small_near_liquidation_by_side():
    d = pd.DataFrame(dict(market=["X", "X", "X", "Y"], size=[1.0, -1.0, 2.0, -5.0], notional=[100.0, 100.0, 200.0, 50.0],
                          liquidation_price=[95.0, 150.0, 50.0, 10.5], account_value=[500.0, 2e6, 5e4, 3e3]))
    g = mw.day_stats(d)
    assert g.loc["X", "nl"] == pytest.approx(100.0)  # small long, liq 5 % away; the 2nd small long is 50 % away
    assert g.loc["X", "sl"] == pytest.approx(300.0) and g.loc["X", "ss"] == 0.0  # the short is a 2 M account
    assert g.loc["Y", "ns"] == pytest.approx(50.0)  # price 10, liq 10.5: 5 % away
    assert g.loc["X", "oi"] == pytest.approx(200.0)


def test_past_percentile_uses_only_the_past():
    v = np.r_[np.arange(30.0), 100.0, -1.0, 15.0]
    p = mw.past_pct(v)
    assert np.isnan(p[:30]).all() and p[30] == pytest.approx(1.0) and p[31] == pytest.approx(0.0)
    assert np.allclose(mw.past_pct(v[:32]), p[:32], equal_nan=True)
