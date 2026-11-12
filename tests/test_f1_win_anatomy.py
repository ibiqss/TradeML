import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_win_anatomy as fa  # noqa: E402


def series(n=60):
    c = np.full(n, 100.0)
    c[10:35] = np.linspace(100, 90, 25)       # falls 10 % over the 24 hours from index 10
    c[35:] = 90.0
    ratio = np.full(n, 2.0)
    ratio[34:] = 3.0                          # crowd more long at the end of the window
    ratio[58:] = 1.5                          # and less long a day later
    oi = np.full(n, 1000.0)
    oi[20:] = 800.0
    oi[34:] = 900.0
    top = np.full(n, 1.0)
    top[34:] = 0.5                            # top-trader positions shift short
    return c, ratio, oi, top


def test_window_measures_short_against_a_long_crowd():
    c, ratio, oi, top = series()
    m = fa.window_measures(-1.0, c, ratio, oi, top, 10)
    assert abs(m["R"] - 0.10) < 1e-12                               # short while the price falls 10 %
    assert abs(m["dCROWD"] - math.log(1.5)) < 1e-12                 # crowd is long and adds: positive
    assert abs(m["dOI"] - math.log(0.9)) < 1e-12 and abs(m["OI_MIN"] - math.log(0.8)) < 1e-12
    assert abs(m["dTOP"] - math.log(2.0)) < 1e-12                   # top traders move to our (short) side: positive
    assert abs(m["dCROWD_NEXT"] - math.log(0.5)) < 1e-12            # next day the crowd retreats: negative
    step = (c[14] / c[10] - 1)
    assert m["BEST4"] > 0 and abs(m["BEST4"] - max(-(c[k + 4] / c[k] - 1) for k in range(10, 31))) < 1e-12 and m["BEST4"] >= -step


def test_window_measures_flip_with_the_side_and_handle_edges():
    c, ratio, oi, top = series()
    lo, sh = fa.window_measures(1.0, c, ratio, oi, top, 10), fa.window_measures(-1.0, c, ratio, oi, top, 10)
    assert lo["R"] == -sh["R"] and lo["dCROWD"] == -sh["dCROWD"] and lo["dTOP"] == -sh["dTOP"] and lo["dOI"] == sh["dOI"]
    assert fa.window_measures(1.0, c, ratio, oi, top, 40) is None                     # window runs past the data
    assert math.isnan(fa.window_measures(1.0, c, ratio, oi, top, 20)["dCROWD_NEXT"])  # next-day ratio is past the data
    bad = oi.copy()
    bad[15] = np.nan
    m = fa.window_measures(1.0, c, ratio, bad, top, 10)
    assert math.isnan(m["OI_MIN"]) and np.isfinite(m["dOI"])


def test_paths_start_at_zero():
    c, ratio, oi, top = series()
    r, cr, o = fa.paths(-1.0, c, ratio, oi, 10)
    assert len(r) == 25 and r[0] == 0 and cr[0] == 0 and o[0] == 0 and abs(r[-1] - 0.10) < 1e-12 and abs(cr[-1] - math.log(1.5)) < 1e-12


def test_liq_intensity():
    h = np.ones(24 * 40)
    h[24 * 35:24 * 36] = 3.0
    assert fa.liq_intensity(h, 24 * 35) == 3.0                           # 72 against a median day of 24
    assert math.isnan(fa.liq_intensity(h, 24 * 29))                      # fewer than 30 prior days
    assert math.isnan(fa.liq_intensity(h, 24 * 39 + 1))                  # window runs past the data
    gap = h.copy()
    gap[24 * 35 + 3] = np.nan
    assert math.isnan(fa.liq_intensity(gap, 24 * 35))                    # missing hour inside the window
    holes = h.copy()
    holes[np.arange(11) * 24 + 24 * 6] = np.nan                          # 11 prior days incomplete -> 19 complete
    assert math.isnan(fa.liq_intensity(holes, 24 * 36)) and fa.liq_intensity(holes, 24 * 37) == 1.0
    assert math.isnan(fa.liq_intensity(np.zeros(24 * 40), 24 * 35))      # zero median


def test_group_labels():
    r = np.r_[np.arange(100.0), np.nan]
    g = fa.group_labels(r)
    assert g[-1] is None and list(pd.Series(g[:100]).value_counts()[list(fa.GROUPS)]) == [10, 30, 20, 30, 10]
    assert g[0] == "worst10" and g[99] == "best10" and g[50] == "mid"


def test_fit_predict_and_block_boot():
    x = np.array([0.0, 1.0, 2.0, 3.0, np.nan])
    b = fa.fit(x, 1 + 2 * x)
    assert np.allclose(b, [1, 2]) and np.allclose(fa.predict(b, [4.0]), [9.0])
    X = np.column_stack([x, np.abs(x) ** 2])
    assert np.allclose(fa.fit(X, 1 + 2 * X[:, 0] - X[:, 1])[:3], [1, 2, -1])
    d = pd.DataFrame(dict(t=[1, 1, 2, 2, 3, 3], v=[1.0, 1.0, 2.0, 2.0, 3.0, 3.0]))
    lo, hi = fa.block_boot(lambda q: q["v"].mean(), d, "t", 500, np.random.default_rng(0))
    assert 1.0 <= lo < 2.0 < hi <= 3.0
    same = pd.DataFrame(dict(t=[1, 2, 3], v=[5.0, 5.0, 5.0]))
    assert fa.block_boot(lambda q: q["v"].mean(), same, "t", 50, np.random.default_rng(0)) == (5.0, 5.0)


def test_period_of():
    h, s = pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC")
    assert [fa.period_of(pd.Timestamp(x, tz="UTC"), h, s) for x in ("2023-12-31", "2024-01-01", "2025-11-01")] == ["half1", "half2", "test"]
