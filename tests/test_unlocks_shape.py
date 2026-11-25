import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import unlocks_shape as us  # noqa: E402


def test_scales():
    sig = pd.Series([0.025, 0.10, np.nan])
    fund = pd.Series([0.0, -0.004, -0.001])
    s = us.scales(sig, fund)
    assert s["V1_VOLRISK"].tolist() == [1.0, 0.5, 1.0]
    assert s["V2_CROWDSKIP"].tolist() == [1.0, 0.0, 1.0]
    assert s["V3_BOTH"].tolist() == [1.0, 0.0, 1.0]


def test_combine_concurrency_weight():
    days = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    ev = pd.DataFrame(dict(entry=[days[0], days[1]], exit=[days[2], days[3]]))
    st = pd.DataFrame({0: [0.01, 0.01, 0.0, 0.0], 1: [0.0, 0.02, 0.02, 0.0]}, index=days)
    m = us.combine(st, ev, pd.Series([1.0, 0.5]))
    assert abs(m[days[0]] - 0.25 * 0.01) < 1e-12  # one active event -> 0.25
    assert abs(m[days[1]] - 0.25 * (0.01 + 0.5 * 0.02)) < 1e-12  # two active -> min(0.25, 0.5)
    assert abs(m[days[2]] - 0.25 * 0.5 * 0.02) < 1e-12
