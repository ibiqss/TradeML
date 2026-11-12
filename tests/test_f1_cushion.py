import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_cushion as fc  # noqa: E402


def arrays():
    c = np.full(40, 100.0)
    c[14:] = 98.0      # falls 2 % in the first 4 hours from index 10
    c[34:] = 95.06     # and 3 % more by hour 24
    ratio = np.full(40, 2.0)
    ratio[34:] = 2.2
    return c, ratio


def test_split_day_short_against_a_long_crowd():
    c, ratio = arrays()
    m = fc.split_day(-1.0, c, ratio, 10, 0.03, 4)
    assert abs(m["r_e"] - 0.02) < 1e-12 and abs(m["r_g"] - 0.03) < 1e-12
    assert m["state"] == "AGAINST"                                         # 2 % >= 0.5 * 3 % * sqrt(4 / 24) = 0.61 %
    assert abs(m["r_g_scaled"] - 0.03 / (0.03 * math.sqrt(20 / 24))) < 1e-12
    assert abs(m["dCROWD_g"] - math.log(1.1)) < 1e-12                      # the long crowd grew in the late window


def test_split_day_states_and_side():
    c, ratio = arrays()
    lo = fc.split_day(1.0, c, ratio, 10, 0.03, 4)
    assert lo["state"] == "FOR" and lo["r_e"] == -fc.split_day(-1.0, c, ratio, 10, 0.03, 4)["r_e"] and lo["dCROWD_g"] < 0
    lim = 0.5 * 0.03 * math.sqrt(4 / 24)
    flat = np.full(40, 100.0)
    flat[14:] = 100.0 * (1 - lim * 0.99)
    assert fc.split_day(-1.0, flat, ratio, 10, 0.03, 4)["state"] == "FLAT"
    edge = np.full(40, 100.0)
    edge[14:] = 100.0 * (1 - lim * 1.01)
    assert fc.split_day(-1.0, edge, ratio, 10, 0.03, 4)["state"] == "AGAINST"
    assert fc.split_day(-1.0, c, ratio, 20, 0.03, 4) is None and fc.split_day(-1.0, c, ratio, 10, float("nan"), 4) is None
    gap = ratio.copy()
    gap[14] = np.nan
    assert math.isnan(fc.split_day(-1.0, c, gap, 10, 0.03, 4)["dCROWD_g"])


def frame():
    t1, t2 = pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-01-02", tz="UTC")
    rows = [(t1, True, "AGAINST", 0.04), (t1, True, "AGAINST", 0.02), (t1, True, "FOR", 0.01), (t1, False, "AGAINST", 0.01), (t1, False, "FOR", 0.00), (t1, True, "FLAT", 9.0),
            (t2, True, "AGAINST", 0.00), (t2, True, "FOR", -0.01), (t2, False, "AGAINST", 0.03), (t2, False, "FOR", 0.02), (t2, False, "FOR", np.nan)]
    return pd.DataFrame(rows, columns=["t", "active", "state", "r_g"])


def test_cell_sums_and_dd():
    S, N, days = fc.cell_sums(frame(), "r_g")
    assert len(days) == 2 and N.tolist() == [[2, 1, 1, 1], [1, 1, 1, 1]] and np.allclose(S, [[0.06, 0.01, 0.01, 0.0], [0.0, -0.01, 0.03, 0.02]])
    # active: against 0.06 / 3 = 0.02, for 0.0 / 2 = 0.0; inactive: against 0.04 / 2 = 0.02, for 0.02 / 2 = 0.01 -> (0.02 - 0.0) - (0.02 - 0.01) = 0.01
    assert abs(fc.dd_from(S, N) - 0.01) < 1e-12
    assert np.isnan(fc.dd_from(S[:, :] * 0, N * 0))


def test_boot_dd_and_verdict():
    rng = np.random.default_rng(0)
    S = np.tile([0.03, 0.0, 0.01, 0.0], (50, 1)) + rng.normal(0, 0.001, (50, 4))
    N = np.ones((50, 4))
    lo, hi, p = fc.boot_dd(S, N, 500, np.random.default_rng(1))
    assert 0.015 < lo < 0.02 < hi < 0.025 and p == 0.0
    assert fc.verdict(0.01, 0.002, 0.02, [0.01, -0.01, 0.02], 0.3) == "DESTEKLENIYOR"
    assert fc.verdict(0.01, -0.002, 0.02, [0.01, -0.01, 0.02], 0.3) == "BELIRSIZ"
    assert fc.verdict(0.01, 0.002, 0.02, [0.01, -0.01, -0.02], 0.3) == "DESTEKLENMIYOR"
    assert fc.verdict(0.01, 0.002, 0.02, [0.01, 0.01, None], -0.1) == "DESTEKLENMIYOR"
    assert fc.verdict(-0.01, -0.02, 0.0, [0.01, 0.01, 0.01], 0.3) == "DESTEKLENMIYOR"
