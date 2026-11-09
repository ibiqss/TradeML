import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import regime_manager as r  # noqa: E402

DAYS = pd.date_range("2022-03-01", periods=800, freq="D", tz="UTC")
COLS = list(r.LEGS)


def legs(seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.001, 0.01, (len(DAYS), 3)), index=DAYS, columns=COLS)


def test_regime_labels():
    idx = DAYS[:4]
    ts = pd.Series([0.5, -0.75, 0.0, 1.0], index=idx)
    pv = pd.Series([0.5, 0.2, 0.9, np.nan], index=idx)
    assert r.regime_labels(ts, pv).tolist() == ["UP/HIVOL", "DOWN/LOVOL", "RANGE/HIVOL", "NA"]


def test_fixed_budget_is_equal():
    x = legs()
    assert (r.budget(x, pd.Series("UP/HIVOL", index=DAYS), "UP/HIVOL", "FIXED") == 1 / 3).all()


def test_regime_budget_drops_a_losing_leg_and_falls_back():
    x = legs()
    x["CROWD_COIL"] = -abs(x["CROWD_COIL"])
    reg = pd.Series("UP/HIVOL", index=DAYS)
    b = r.budget(x, reg, "UP/HIVOL", "REGIME")
    assert b["CROWD_COIL"] == 0.0 and abs(b.sum() - 1) < 1e-12
    assert (r.budget(x, reg, "DOWN/LOVOL", "REGIME") == 1 / 3).all()  # no history in the cell
    y = -abs(legs())
    assert (r.budget(y, reg, "UP/HIVOL", "REGIME") == 1 / 3).all()


def test_protected_budget_keeps_f1():
    x = legs()
    x["F1"] = -abs(x["F1"])
    x["CROWD_COIL"] = -abs(x["CROWD_COIL"])
    reg = pd.Series("UP/HIVOL", index=DAYS)
    b = r.budget(x, reg, "UP/HIVOL", "F1_PROTECTED")
    assert abs(b["F1"] - 1 / 3) < 1e-12 and abs(b["BREAK_AGAINST"] - 2 / 3) < 1e-12 and b["CROWD_COIL"] == 0.0
    y = x.assign(BREAK_AGAINST=-abs(x["BREAK_AGAINST"]))
    b2 = r.budget(y, reg, "UP/HIVOL", "F1_PROTECTED")
    assert abs(b2["BREAK_AGAINST"] - 1 / 3) < 1e-12 and abs(b2["CROWD_COIL"] - 1 / 3) < 1e-12


def test_walk_weights_ignore_the_future():
    x = legs()
    reg = pd.Series(np.where(np.arange(len(DAYS)) % 2, "UP/HIVOL", "DOWN/LOVOL"), index=DAYS)
    start = pd.Timestamp("2023-03-01", tz="UTC")
    a = r.walk(x, reg, start, "REGIME")
    cut = pd.Timestamp("2023-09-01", tz="UTC")
    y = x.copy()
    y.loc[y.index >= cut] = 5.0
    b = r.walk(y, reg, start, "REGIME")
    assert np.allclose(a[a.index < cut], b[b.index < cut])
    assert a.index[0] == start


def test_apply_charges_rebalancing_on_weight_change():
    idx = DAYS[:3]
    x = pd.DataFrame(0.0, index=idx, columns=COLS)
    w = pd.DataFrame([[1.0, 0, 0], [2.0, 0, 0], [2.0, 0, 0]], index=idx, columns=COLS)
    e = pd.DataFrame(0.5, index=idx, columns=COLS)
    net, cost = r.apply(x, w, e, rebal=0.001)
    assert cost.tolist() == [0.0, 0.0005, 0.0] and abs(net.iloc[1] + 0.0005) < 1e-12


def test_worst_3m():
    idx = pd.date_range("2023-01-15", periods=5, freq="MS", tz="UTC")
    x = pd.Series([0.1, -0.05, -0.02, -0.03, 0.2], index=idx)
    assert abs(r.worst_3m(x) + 0.10) < 1e-12
