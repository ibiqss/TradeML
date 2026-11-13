import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_largecaps as fl  # noqa: E402


def test_with_coin_equal_weight_scaled_to_core_volatility():
    idx = pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC")
    core = pd.DataFrame(dict(A=[0.01, -0.02, 0.03, 0.0, 0.01, -0.01], B=[0.0, 0.01, -0.01, 0.02, 0.0, 0.01], C=[0.02, 0.0, 0.0, -0.01, 0.01, 0.0]), index=idx)
    cand = pd.Series([0.04, 0.0, -0.02, 0.01], index=idx[:4])               # missing days count as flat
    mask = np.array([True] * 4 + [False] * 2)
    base, p = fl.with_coin(core, cand, mask)
    assert np.allclose(base, core.mean(axis=1))
    rawp = (core.sum(axis=1) + cand.reindex(idx).fillna(0.0)) / 4
    assert np.allclose(p, rawp * (base[mask].std() / rawp[mask].std())) and abs(p[mask].std() - base[mask].std()) < 1e-12


def test_decide_gates():
    ok = dict(sel_sharpe=0.7, totals=dict(half1=1.0, half2=0.0, test=3.0), p=0.10, q=0.20, base_sharpes=(1.5, 1.2), with_sharpes=(1.5, 1.2))
    assert fl.decide(**ok)[0] == "PAPER-ADAYI"
    for change in (dict(sel_sharpe=0.69), dict(sel_sharpe=float("nan")), dict(totals=dict(half1=1.0, half2=-0.1, test=3.0)), dict(totals=dict(half1=None, half2=1.0, test=3.0)),
                   dict(p=0.11), dict(q=0.21), dict(with_sharpes=(1.49, 1.3)), dict(with_sharpes=(1.6, 1.19))):
        assert fl.decide(**{**ok, **change})[0] == "RED"


def test_entries_counts_new_positions_and_flips():
    assert fl.entries([0, 0.5, 0.5, 0, -0.3, -0.3, 0.2, np.nan, 0.2]) == 4   # flat->long, flat->short, short->long, flat->long
    assert fl.entries([0, 0, 0]) == 0
