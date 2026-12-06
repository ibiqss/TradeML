import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import xsm_quant_harvest as xqh  # noqa: E402
import xsm_stops_minute as xsm_m  # noqa: E402


def _ks(rows):
    idx = pd.date_range("2025-01-05", periods=len(rows), freq="D", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


def test_parity_none_matches_xsm_stops_minute_leg():
    ks = _ks([
        (100, 110, 95, 105),
        (105, 112, 98, 102),
        (102, 108, 45, 55),  # triggers STOP50 on LONG
        (55, 60, 50, 58),
    ])
    fd = pd.Series(0.0002, index=ks.index)
    xsm_m.STATE["mode"] = "daily"
    r1, _ = xqh.simulate_xsm_leg(ks, fd, ks.index[0], 1.0, 0.05, None)
    r2, _ = xsm_m.leg(ks, fd, ks.index[0], 7, 1.0, 0.05, None, 0.50)
    r2d = r2.to_dict() if hasattr(r2, "to_dict") else r2
    assert set(r1) == set(r2d)
    assert max(abs(r1[k] - r2d[k]) for k in r1) < 1e-12


def test_conservative_stop_first_tie_break_on_same_bar():
    # Bar touches BOTH +30% TP (130) AND -50% STOP (50) -> STOP50 MUST win conservatively
    ks = _ks([(100, 140, 40, 120), (120, 125, 115, 122)])
    fd = pd.Series(0.0, index=ks.index)
    r, st = xqh.simulate_xsm_leg(ks, fd, ks.index[0], 1.0, 0.05, dict(tp_kind="FIXED", sides="LONG", tp=0.25, frac=1.0))
    assert st["stopped"] is True and st["tp_fills"] == 0 and len(r) == 1


def test_partial_tp_and_inv_vol_weights():
    # LONG hits +25% on day 1 -> 50% closes at 125, remaining 50% rides to day 6
    ks = _ks([
        (100, 105, 98, 102),
        (102, 130, 101, 110),  # hits 125 TP!
        (110, 112, 108, 110),
        (110, 112, 108, 110),
        (110, 112, 108, 110),
        (110, 112, 108, 110),
        (110, 112, 108, 110),
    ])
    fd = pd.Series(0.0, index=ks.index)
    r, st = xqh.simulate_xsm_leg(ks, fd, ks.index[0], 1.0, 0.05, dict(tp_kind="FIXED", sides="LONG", tp=0.25, frac=0.5))
    assert st["tp_fills"] == 1 and len(r) == 7 and not st["stopped"]
    # Partial profit beats holding 100% to close 110
    r_base, _ = xqh.simulate_xsm_leg(ks, fd, ks.index[0], 1.0, 0.05, None)
    assert sum(r.values()) > sum(r_base.values())

    # Inverse-vol weights always sum to exact 0.50 and respect [0.04, 0.25] bounds
    w = xqh.inv_vol_weights([0.02, 0.05, 0.10, 0.30], total_side_w=0.50)
    assert np.isclose(sum(w), 0.50)
    assert w[0] > w[1] > w[2] > w[3]
    assert all(0.04 - 1e-9 <= x <= 0.25 + 1e-9 for x in w)
