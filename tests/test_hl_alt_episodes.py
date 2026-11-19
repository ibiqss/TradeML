import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import hl_alt_episodes as he  # noqa: E402


def frame(vals):
    return pd.DataFrame({"A": vals}, dtype=float)


def test_episode_hysteresis_and_direction():
    x = frame([0.2, 1.1, 0.8, 0.6, 0.4, -1.2, -0.7, 0.3])
    ok = pd.DataFrame(True, index=x.index, columns=x.columns)
    s = he.episodes(x, ok)["A"].tolist()
    assert s == [0, -1, -1, -1, 0, 1, 1, 0]  # crowd long -> short; stays open above 0.5


def test_episode_closes_when_coin_leaves_universe_and_gate():
    x = frame([1.5, 1.5, 1.5, 1.5])
    ok = pd.DataFrame({"A": [True, False, True, True]})
    assert he.episodes(x, ok)["A"].tolist() == [-1, 0, -1, -1]
    gate = pd.DataFrame({"A": [False, True, True, True]})
    assert he.episodes(x, pd.DataFrame(True, index=x.index, columns=x.columns), gate=gate)["A"].tolist() == [0, -1, -1, -1]


def test_weights_hedged_sum_zero_and_cap():
    side = pd.DataFrame({"A": [-1.0], "B": [0.0], "C": [0.0], "D": [0.0]})
    ok = pd.DataFrame(True, index=side.index, columns=side.columns)
    w = he.weights(side, ok)
    assert np.isclose(w.sum(axis=1).iloc[0], 0)
    assert np.isclose(w.loc[0, "A"], -0.1 + 0.025)  # 1 / max(1, 10), plus hedge 0.1 / 4
    assert np.isclose(he.weights(side, ok, hedge=False).loc[0, "A"], -0.1)


def test_book_lag_and_turnover():
    w = pd.DataFrame({"A": [0.1, 0.1, 0.0, 0.0], "B": [-0.1, -0.1, 0.0, 0.0]})
    r = pd.DataFrame({"A": [0.0, 0.0, 0.05, 0.0], "B": [0.0, 0.0, -0.05, np.nan]})
    b = he.book(w, r, lag=2, cost=1e-3)
    assert np.isclose(b.loc[2, "gross"], 0.01)
    assert np.isclose(b.loc[2, "net"], 0.01 - 0.2 * 1e-3)
    assert np.isclose(b.loc[3, "gross"], 0.0)
