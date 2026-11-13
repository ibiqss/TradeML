import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import hl_cohorts as hc  # noqa: E402


def test_pain_by_side_small_accounts_only():
    #        long +10 %, long -20 %, short +5 % (price fell), short -10 %, big long ignored
    size = [1.0, 1.0, -1.0, -1.0, 5.0]
    notional = [110.0, 80.0, -95.0, 110.0, 500.0]   # mark = |notional| / |size|
    entry = [100.0, 100.0, 100.0, 100.0, 50.0]
    small = [True, True, True, True, False]
    p = hc.pain(size, notional, entry, small)
    assert abs(p["UW_long"] - 80 / 190) < 1e-12 and abs(p["U_long"] - (110 * 0.10 + 80 * -0.20) / 190) < 1e-12
    assert abs(p["UW_short"] - 110 / 205) < 1e-12 and abs(p["U_short"] - (95 * 0.05 + 110 * -0.10) / 205) < 1e-12
    assert math.isnan(hc.pain([1.0], [100.0], [100.0], [False])["UW_long"])


def test_liq_map_distance_and_sides():
    size = [1.0, 1.0, 1.0, -1.0, -1.0, 1.0]
    notional = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]      # mark 100 everywhere
    liq = [96.0, 94.0, np.nan, 104.0, 106.0, 101.0]             # long 4 % below (in), 6 % (out), none, short 4 % above (in), 6 % (out), long with liq above mark (out)
    dn, up = hc.liq_map(size, notional, liq)
    assert abs(dn - 100 / 400) < 1e-12 and abs(up - 100 / 400) < 1e-12
    assert hc.liq_map([1.0], [100.0], [95.0])[0] == 1.0                                  # exactly 5 % counts
    assert all(math.isnan(v) for v in hc.liq_map([-1.0], [100.0], [104.0]))              # no long notional


def test_cohorts_need_history_and_a_position_today():
    idx = [f"w{i}" for i in range(90)]
    ret = pd.Series(np.arange(90.0), index=idx)
    cnt = pd.Series(25, index=idx)
    cnt["w0"] = 5                                 # too few transitions: excluded although it is the worst
    present = pd.Index(idx[:-1])                  # w89, the best, holds nothing today
    los, win = hc.cohorts(ret, cnt, present)
    assert "w0" not in los and "w89" not in win and "w1" in los and "w88" in win
    assert (len(los), len(win)) == (29, 30)  # 88 eligible wallets (w1..w88): returns <= the 1/3 quantile and >= the 2/3 quantile
    assert not set(los) & set(win)
    assert len(hc.cohorts(ret[:20], cnt, present)[0]) == 0                               # fewer than 30 eligible wallets


def test_partial_rho_removes_the_control():
    rng = np.random.default_rng(0)
    z = rng.normal(size=400)
    x, y = z + rng.normal(scale=0.3, size=400), z + rng.normal(scale=0.3, size=400)     # related only through z
    assert hc.hp.rho(x, y) > 0.7 and abs(hc.partial_rho(x, y, [z])) < 0.15
    w = rng.normal(size=400)
    assert hc.partial_rho(x + w, y + w, [z]) > 0.5                                       # a link that does not go through z survives
    assert abs(hc.partial_rho(x, y, []) - hc.hp.rho(x, y)) < 1e-9 and math.isnan(hc.partial_rho(x[:5], y[:5], [z[:5]]))


def test_verdict_rule():
    assert hc.verdict(0.2, [0.05, 0.3], dict(pre=0.1, post=0.2), 1) == "DESTEKLENIYOR"
    assert hc.verdict(0.2, [-0.05, 0.3], dict(pre=0.1, post=0.2), 1) == "BELIRSIZ"
    assert hc.verdict(0.2, [0.05, 0.3], dict(pre=-0.1, post=0.2), 1) == "BELIRSIZ"
    assert hc.verdict(0.2, [0.05, 0.3], dict(pre=None, post=0.2), 1) == "BELIRSIZ"
    assert hc.verdict(-0.2, [-0.3, -0.05], dict(h1=-0.1, h2=-0.2), -1) == "DESTEKLENIYOR"
    assert hc.verdict(0.2, [0.05, 0.3], dict(pre=0.1, post=0.2), -1) == "DESTEKLENMIYOR"
    assert hc.verdict(float("nan"), [None, None], {}, 1) == "DESTEKLENMIYOR"


def test_split_periods_falls_back_to_halves():
    day = pd.date_range("2026-01-01", periods=100, freq="D", tz="UTC")
    assert list(hc.split_periods(day, ["pre"] * 40 + ["post"] * 60)) == ["pre"] * 40 + ["post"] * 60
    sp = hc.split_periods(day, ["pre"] * 10 + ["post"] * 90)
    assert list(sp[:10]) == [None] * 10 and list(sp[10:55]) == ["h1"] * 45 and list(sp[55:]) == ["h2"] * 45


def test_trailing_and_forward_windows():
    d0 = pd.Timestamp("2026-01-10", tz="UTC")
    mk = lambda pnl, gross: pd.DataFrame(dict(pnl=[pnl], gross=[gross]), index=["a"])  # noqa: E731
    trans = {d0 - pd.Timedelta(days=60): mk(100.0, 1000.0), d0 - pd.Timedelta(days=59): mk(10.0, 1000.0), d0: mk(20.0, 1000.0), d0 + pd.Timedelta(days=1): mk(-30.0, 1000.0),
             d0 + pd.Timedelta(days=30): mk(-10.0, 1000.0), d0 + pd.Timedelta(days=31): mk(500.0, 1000.0)}
    r, n = hc.trailing(trans, d0)
    assert abs(r["a"] - 30 / 2000) < 1e-12 and n["a"] == 2          # the transition exactly 60 days back is outside, the one ending today is inside
    r, n = hc.forward(trans, d0)
    assert abs(r["a"] + 40 / 2000) < 1e-12 and n["a"] == 2          # today's transition is past, day + 30 is inside, day + 31 outside
