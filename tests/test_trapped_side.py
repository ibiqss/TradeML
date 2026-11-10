import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import research_eval as e  # noqa: E402
import trapped_side as t  # noqa: E402

DAYS = pd.date_range("2023-01-01", periods=4, freq="D", tz="UTC")


def d(**kw):
    x = pd.DataFrame(dict(r72z=0.0, P_oi=0.5, funding=0.0), index=DAYS)
    for k, v in kw.items():
        x[k] = v
    return x


def test_trapped_longs():
    assert (t.trapped_longs(d(r72z=-1.2, P_oi=0.9, funding=0.5)) == -1.0).all()
    for kw in (dict(r72z=-0.9, P_oi=0.9, funding=0.5), dict(r72z=-1.2, P_oi=0.7, funding=0.5), dict(r72z=-1.2, P_oi=0.9, funding=0.0)):
        assert (t.trapped_longs(d(**kw)) == 0.0).all()


def test_trapped_shorts():
    assert (t.trapped_shorts(d(r72z=1.2, P_oi=0.9, funding=-0.5)) == 1.0).all()
    for kw in (dict(r72z=0.9, P_oi=0.9, funding=-0.5), dict(r72z=1.2, P_oi=0.7, funding=-0.5), dict(r72z=1.2, P_oi=0.9, funding=0.0)):
        assert (t.trapped_shorts(d(**kw)) == 0.0).all()


def test_longs_paying():
    assert (t.longs_paying(d(r72z=-1.0, funding=1.0)) == -1.0).all()
    assert (t.longs_paying(d(r72z=-1.0, funding=0.99)) == 0.0).all()
    assert (t.longs_paying(d(r72z=-0.99, funding=2.0)) == 0.0).all()


def test_missing_inputs_give_no_signal():
    for fn in t.RULES.values():
        assert (fn(d(r72z=np.nan, P_oi=np.nan, funding=np.nan)) == 0.0).all()


def test_rules_are_causal():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2023-01-01", periods=200, freq="D", tz="UTC")
    x = pd.DataFrame(dict(r72z=rng.normal(0, 1.5, 200), P_oi=rng.uniform(0, 1, 200), funding=rng.normal(0, 1.5, 200)), index=idx)
    for fn in t.RULES.values():
        assert e.causal_ok(fn, {"X": x}, [30, 90, 199])[0]


GOOD = dict(n=40, mean_net=0.01, p=0.05, q=0.1, p_random=0.05, period_means=dict(half1=0.0, half2=0.01, test=0.01), mean_stress=0.002, group_means=dict(CORE=0.01, ALTS=0.0))


def test_decide_passes_only_with_every_gate():
    assert t.decide(**GOOD)[0] == "PAPER-IZLEME"


@pytest.mark.parametrize("k,v", [("n", 29), ("mean_net", -0.001), ("p", 0.11), ("q", 0.21), ("p_random", 0.2), ("period_means", dict(half1=-0.001, half2=0.01, test=0.01)), ("mean_stress", 0.0), ("group_means", dict(CORE=0.01, ALTS=-0.001)), ("group_means", dict(CORE=None, ALTS=0.01))])
def test_decide_rejects_each_failure(k, v):
    assert t.decide(**dict(GOOD, **{k: v}))[0] == "RED"
