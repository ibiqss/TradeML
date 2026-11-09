import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import regime_cell_rules as r  # noqa: E402
import research_eval as e  # noqa: E402

DAYS = pd.date_range("2023-01-01", periods=5, freq="D", tz="UTC")


def frame(cell, **kw):
    d = pd.DataFrame(dict(cell=cell, P_r72z=0.5, P_volume=0.5, P_taker=0.5, P_oi=0.5, funding=0.0, r24=0.0, sig=0.02, pos30=0.5), index=DAYS)
    for k, v in kw.items():
        d[k] = v
    return d


CASES = [
    (r.cell_up_hv, "UP/HIVOL", dict(P_r72z=0.9, P_volume=0.9), 1.0),
    (r.cell_up_lv, "UP/LOVOL", dict(P_taker=0.9), 1.0),
    (r.cell_dn_hv, "DOWN/HIVOL", dict(r24=0.03), -1.0),
    (r.cell_dn_lv, "DOWN/LOVOL", dict(P_oi=0.9, funding=0.5), -1.0),
    (r.cell_rg_lv, "RANGE/LOVOL", dict(pos30=0.9), -1.0),
    (r.cell_rg_hv, "RANGE/HIVOL", dict(r24=0.05), -1.0),
]


@pytest.mark.parametrize("fn,cell,kw,side", CASES)
def test_rule_fires_in_its_cell_with_its_side(fn, cell, kw, side):
    assert (fn(frame(cell, **kw)) == side).all()


@pytest.mark.parametrize("fn,cell,kw,side", CASES)
def test_rule_is_flat_outside_its_cell(fn, cell, kw, side):
    other = "RANGE/HIVOL" if cell != "RANGE/HIVOL" else "UP/LOVOL"
    assert (fn(frame(other, **kw)) == 0.0).all()


@pytest.mark.parametrize("fn,cell,kw,side", CASES)
def test_rule_is_flat_without_its_condition(fn, cell, kw, side):
    assert (fn(frame(cell)) == 0.0).all()


def test_range_rules_have_both_sides():
    assert (r.cell_rg_lv(frame("RANGE/LOVOL", pos30=0.1)) == 1.0).all()
    assert (r.cell_rg_hv(frame("RANGE/HIVOL", r24=-0.05)) == 1.0).all()


def test_short_rules_need_their_threshold():
    assert (r.cell_dn_hv(frame("DOWN/HIVOL", r24=0.01)) == 0.0).all()
    assert (r.cell_dn_lv(frame("DOWN/LOVOL", P_oi=0.9, funding=-0.1)) == 0.0).all()


def test_rules_are_causal():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2023-01-01", periods=200, freq="D", tz="UTC")
    d = pd.DataFrame(dict(cell=rng.choice(["UP/HIVOL", "UP/LOVOL", "DOWN/HIVOL", "DOWN/LOVOL", "RANGE/HIVOL", "RANGE/LOVOL"], 200), P_r72z=rng.uniform(0, 1, 200), P_volume=rng.uniform(0, 1, 200), P_taker=rng.uniform(0, 1, 200), P_oi=rng.uniform(0, 1, 200), funding=rng.normal(0, 1, 200), r24=rng.normal(0, 0.05, 200), sig=0.02, pos30=rng.uniform(0, 1, 200)), index=idx)
    for fn, *_ in CASES:
        assert e.causal_ok(fn, {"X": d}, [30, 90, 150, 199])[0]
