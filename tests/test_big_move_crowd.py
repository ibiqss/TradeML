import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import big_move_crowd as m  # noqa: E402

DAYS = pd.date_range("2023-01-01", periods=300, freq="D", tz="UTC")


def frame(**kw):
    d = pd.DataFrame(dict(c=100.0, sig=0.02, z=0.0, P_rv=0.5, P_div=0.5), index=DAYS)
    for k, v in kw.items():
        d[k] = v
    return d


def up_break():
    c = pd.Series(100.0, index=DAYS)
    c.iloc[100] = 120.0
    p = pd.Series(0.5, index=DAYS)
    p.iloc[97] = 0.1
    return c, p


def test_break_against_needs_the_crowd_on_the_other_side():
    c, p = up_break()
    assert m.break_against(frame(c=c, P_rv=p, z=-1.0)).iloc[100] == 1.0
    assert m.break_against(frame(c=c, P_rv=p, z=1.0)).iloc[100] == 0.0
    assert m.break_against(frame(c=c, P_rv=p, z=-0.3)).iloc[100] == 0.0


def test_idle_break_only_when_the_crowd_is_neutral_and_known():
    c, _ = up_break()
    assert m.idle_break(frame(c=c, z=0.2)).iloc[100] == 1.0
    assert m.idle_break(frame(c=c, z=-0.75)).iloc[100] == 0.0
    assert m.idle_break(frame(c=c, z=np.nan)).iloc[100] == 0.0


def test_top_vs_retail_sides_and_missing_data():
    p = pd.Series(0.9, index=DAYS)
    assert (m.top_vs_retail(frame(P_div=p)) == 1.0).all()
    assert (m.top_vs_retail(frame(P_div=p - 0.8)) == -1.0).all()
    assert (m.top_vs_retail(frame(P_div=np.nan)) == 0.0).all()


def test_crowd_coil_trades_against_the_crowd_in_quiet_markets():
    p = pd.Series(0.1, index=DAYS)
    assert (m.crowd_coil(frame(P_rv=p, z=1.0)) == -1.0).all()
    assert (m.crowd_coil(frame(P_rv=p, z=-1.0)) == 1.0).all()
    assert (m.crowd_coil(frame(P_rv=p, z=0.5)) == 0.0).all()
    assert (m.crowd_coil(frame(P_rv=p + 0.5, z=1.0)) == 0.0).all()
    assert (m.crowd_coil(frame(P_rv=p, z=np.nan)) == 0.0).all()


def test_crowd_state():
    assert m.crowd_state(-1.0, 1.0) == "against"
    assert m.crowd_state(1.0, 1.0) == "same"
    assert m.crowd_state(0.2, 1.0) == "idle"
    assert m.crowd_state(float("nan"), 1.0) == "missing"
