import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import big_move_study as b  # noqa: E402

DAYS = pd.date_range("2023-01-01", periods=400, freq="D", tz="UTC")


def frame(**kw):
    d = pd.DataFrame(dict(c=100.0, sig=0.02, r24=0.0, r72=0.0, pos30=0.5, funding=0.0, P_rv=0.5, P_oi=0.5, P_volume=0.5), index=DAYS)
    for k, v in kw.items():
        d[k] = v
    return d


def test_trailing_pct_ignores_the_future_and_the_current_value():
    x = pd.Series(np.arange(300, dtype=float))
    a = b.trailing_pct(x, win=100, minp=50)
    y = x.copy()
    y.iloc[200:] = -5.0
    c = b.trailing_pct(y, win=100, minp=50)
    assert a.iloc[:200].equals(c.iloc[:200]) or np.allclose(a.iloc[:200].fillna(-1), c.iloc[:200].fillna(-1))
    assert a.iloc[:50].isna().all()
    assert a.iloc[150] == 1.0  # larger than all of its past
    assert c.iloc[200] == 0.0  # smaller than all of its past


def test_forward_norm_hand_value():
    c = pd.Series([100.0, 101.0, 102.0, 110.0])
    sig = pd.Series([0.02] * 4)
    n = b.forward_norm(c, sig, 3)
    assert abs(n.iloc[0] - math.log(1.1) / (0.02 * math.sqrt(3))) < 1e-12
    assert n.iloc[1:].isna().all()


def test_one_at_a_time_blocks_during_the_hold():
    assert b.one_at_a_time([1, 1, -1, 1, 0, 0, -1], 3) == [0, 3, 6]


def test_weights_fix_size_and_side_at_entry():
    idx = pd.RangeIndex(6)
    w, ent = b.weights(pd.Series([1.0, -1, 0, 0, -1, 0], index=idx), pd.Series([2.0, 9, 9, 9, 0.5, 9], index=idx), 3)
    assert ent == [0, 4]
    assert w.tolist() == [2.0, 2.0, 2.0, 0.0, -0.5, -0.5]


def test_bh_hand_values():
    q = b.bh(dict(a=0.01, b=0.04, c=0.03, d=0.5))
    assert abs(q["a"] - 0.04) < 1e-12
    assert abs(q["c"] - 0.16 / 3) < 1e-12
    assert abs(q["b"] - 0.16 / 3) < 1e-12
    assert q["d"] == 0.5


def test_boot_ratio_diff_estimate_and_sign():
    rng = np.random.default_rng(1)
    est, p = b.boot_ratio_diff([5.0] * 40, [10.0] * 40, [2.0] * 40, [10.0] * 40, 200, rng)
    assert abs(est - 0.3) < 1e-12
    assert p == 0.0


def test_coil_break_needs_a_recent_coil_and_a_new_extreme():
    c = pd.Series(100.0, index=DAYS)
    c.iloc[100] = 120.0
    c.iloc[200] = 80.0
    p = pd.Series(0.5, index=DAYS)
    p.iloc[97] = 0.1  # coil before the up break only
    s = b.coil_break(frame(c=c, P_rv=p))
    assert s.iloc[100] == 1.0
    assert s.iloc[200] == 0.0
    p2 = p.copy()
    p2.iloc[197] = 0.1
    assert b.coil_break(frame(c=c, P_rv=p2)).iloc[200] == -1.0


def test_coil_break_does_not_use_the_decision_day_coil():
    c = pd.Series(100.0, index=DAYS)
    c.iloc[100] = 120.0
    p = pd.Series(0.5, index=DAYS)
    p.iloc[100] = 0.1
    assert b.coil_break(frame(c=c, P_rv=p)).iloc[100] == 0.0


def test_lever_coil_trades_against_funding_only_when_price_is_still():
    s = pd.Series(0.0, index=DAYS)
    p = s + 0.9
    assert (b.lever_coil(frame(P_oi=p, funding=1.0)) == -1.0).all()
    assert (b.lever_coil(frame(P_oi=p, funding=-1.0)) == 1.0).all()
    assert (b.lever_coil(frame(P_oi=p, funding=1.0, r72=0.2)) == 0.0).all()
    assert (b.lever_coil(frame(P_oi=s + 0.5, funding=1.0)) == 0.0).all()


def test_range_press_and_impulse_sides():
    s = pd.Series(0.1, index=DAYS)
    assert (b.range_press(frame(P_rv=s, pos30=0.9)) == 1.0).all()
    assert (b.range_press(frame(P_rv=s, pos30=0.1)) == -1.0).all()
    assert (b.range_press(frame(P_rv=s + 0.5, pos30=0.9)) == 0.0).all()
    v = pd.Series(0.9, index=DAYS)
    assert (b.impulse(frame(P_volume=v, r24=-0.05)) == -1.0).all()
    assert (b.impulse(frame(P_volume=v, r24=0.01)) == 0.0).all()


def test_no_crowd_input_in_the_panel_or_rules():
    src = Path(b.__file__).read_text(encoding="utf-8")
    code = src.split('"""', 2)[2]
    for name in ("z24", "count_long_short", "toptrader"):
        assert name not in code
