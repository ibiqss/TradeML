"""Regime-based direction rules from closing prices only (plan analysis/reports/regime_direction_20261109/PLAN_regime_direction.md).
Each rule takes the daily frame of research_eval and returns -1 / 0 / +1 known at the decision."""
from __future__ import annotations

import numpy as np
import pandas as pd

UP, DOWN = 0.5, -0.5


def tsmom(d):
    """Mean sign of the 7, 14, 28 and 56 day returns; NaN until 56 days exist."""
    c = d["c"]
    return sum(np.sign(c / c.shift(n) - 1) for n in (7, 14, 28, 56)) / 4


def trend_both(d):
    t = tsmom(d)
    return pd.Series(np.where(t >= UP, 1.0, np.where(t <= DOWN, -1.0, 0.0)), index=d.index)


def trend_short(d):
    return pd.Series(np.where(tsmom(d) <= DOWN, -1.0, 0.0), index=d.index)


def range_fade(d):
    t = tsmom(d)
    flat = (t > DOWN) & (t < UP)
    return pd.Series(np.where(flat & (d["pos30"] >= 0.8), -1.0, np.where(flat & (d["pos30"] <= 0.2), 1.0, 0.0)), index=d.index)


def regime_flip(d):
    t = tsmom(d)
    p = t.shift(1)
    return pd.Series(np.where((t >= UP) & (p < UP), 1.0, np.where((t <= DOWN) & (p > DOWN), -1.0, 0.0)), index=d.index)
