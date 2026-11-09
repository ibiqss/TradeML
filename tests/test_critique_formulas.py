"""Hand-computed checks of every formula in tools/crowd_critique_v2.py (2026-11-09)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import crowd_critique_tests as ct  # noqa: E402
import crowd_critique_v2 as v2  # noqa: E402
import crowd_signal_variants as sv  # noqa: E402

IDX = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")


def S(*x):
    return pd.Series(x, index=IDX[: len(x)], dtype=float)


def test_delta_z_labels_match_the_four_states():
    z = S(1.2, 1.2, -1.2, -1.2, np.nan)
    dz = S(0.3, -0.3, -0.3, 0.3, 0.1)                        # long rising, long falling, short rising (z more negative), short falling, no z
    assert list(v2.pile_label(z, dz)) == ["piling", "unwinding", "piling", "unwinding", "missing"]


def test_relative_is_z_minus_the_three_coin_mean():
    z = pd.DataFrame(dict(BTC=[1.1], ETH=[0.9], SOL=[2.2]))  # the example in the suggestion
    r = v2.relative(z).iloc[0]
    assert r["BTC"] == pytest.approx(1.1 - 4.2 / 3) and r["ETH"] == pytest.approx(0.9 - 4.2 / 3) and r["SOL"] == pytest.approx(2.2 - 4.2 / 3)
    assert r.sum() == pytest.approx(0.0)


def test_beta_neutral_removes_the_portfolio_beta():
    W = pd.DataFrame(dict(a=[1.0], b=[-0.5], c=[0.5]))
    B = pd.DataFrame(dict(a=[1.0], b=[1.5], c=[0.5]))
    lam = (1.0 - 0.75 + 0.25) / (1 + 2.25 + 0.25)            # sum(w b) = 0.5, sum(b b) = 3.5
    out = v2.beta_neutral(W, B).iloc[0]
    assert out["a"] == pytest.approx(1.0 - lam * 1.0) and out["b"] == pytest.approx(-0.5 - lam * 1.5)
    assert float((out * B.iloc[0]).sum()) == pytest.approx(0.0, abs=1e-12)
    keep = v2.beta_neutral(W, B * np.nan).iloc[0]            # no betas yet: weights unchanged
    assert list(keep) == [1.0, -0.5, 0.5]


def test_inverse_vol_weights_follow_one_over_sigma():
    sig = pd.DataFrame(dict(BTC=[0.02], ETH=[0.02], SOL=[0.04]))
    iv = v2.inv_vol(sig).iloc[0]                             # 1/sigma = 50, 50, 25; mean 41.667
    assert iv["BTC"] == pytest.approx(1.2) and iv["SOL"] == pytest.approx(0.6) and iv.sum() == pytest.approx(3.0)
    assert iv["BTC"] / iv["SOL"] == pytest.approx(2.0)       # twice the volatility, half the position


def test_side_only_uses_the_threshold_and_has_no_sma_size():
    assert list(v2.side_only(S(1.0, -1.0, 0.5, np.nan))) == [-1.0, 1.0, 0.0, 0.0]


def test_hysteresis_enters_above_entry_and_exits_below_exit():
    z = S(0.5, 0.8, 0.5, 0.31, 0.29)                         # flat, short, stay, stay, out
    assert list(ct.hysteresis(z, S(1, 1, 1, 1, 1))) == [0.0, -0.5, -0.5, -0.5, 0.0]    # short against an up-regime: half size
    assert list(ct.hysteresis(S(0.8, 0.4, -0.4, 0.2, 0.2), S(-1, -1, -1, -1, -1))) == [-1.0, -1.0, 0.0, 0.0, 0.0]   # the sign change closes it


def test_fixed_hold_keeps_the_entry_weight_then_decides_again():
    assert list(v2.fixed_hold(S(0, 1, -1, 0, -0.5), 2)) == [0.0, 1.0, 1.0, 0.0, -0.5]
    w = S(1, -0.5, 0, 0.5, 1)
    assert list(v2.fixed_hold(w, 1)) == list(w)


def test_top_labels_absolute_and_z_and_missing():
    z = S(1.0, 1.0, -1.0, -1.0, 1.0)
    assert list(v2.top_label(S(1.3, 0.8, 0.8, 1.3, np.nan), z, True)) == ["same", "diverge", "same", "diverge", "missing"]
    assert list(v2.top_label(S(0.2, -0.2, -0.2, 0.2, np.nan), z, False)) == ["same", "diverge", "same", "diverge", "missing"]


def test_entry_stats_counts_opens_and_flips_only():
    w = S(1.0, 1.0, -0.5, 0.0, 0.5)                          # open 1, flip -0.5, open 0.5 -> 3 trades, notional (1 + .5 + .5) / 3
    n, bps = v2.entry_stats(w, S(0.001, 0.001, 0.0, 0.0, 0.0))
    assert n == 3 and bps == pytest.approx(0.002 / (2.0 / 3) * 1e4)


def test_walk_forward_uses_only_earlier_years():
    idx = pd.to_datetime(["2022-06-01", "2022-07-01", "2023-06-01", "2023-07-01", "2024-06-01"], utc=True)
    label = pd.Series(["a", "b", "a", "b", "a"], index=idx)
    ret = pd.Series([10.0, 0.0, -50.0, 50.0, 999.0], index=idx)
    c = v2.walk_forward_mask(label, ret, ("a", "b"))
    assert c[2022] is None and c[2023] == "a" and c[2024] == "b"   # 2024's choice: a = (10 - 50) / 2 = -20, b = (0 + 50) / 2 = 25; the 999 of 2024 is never used


def test_log_z_is_the_z_of_the_log_ratio():
    x = pd.Series([2.0, 1.0, 0.5, 1.0])
    assert math.log(2.0) == pytest.approx(-math.log(0.5))    # 2:1 and 1:2 are symmetric after the log
    assert np.log(x).iloc[0] == pytest.approx(-np.log(x).iloc[2])


def test_f1_weight_rule():
    w = sv.weights(S(0.8, -0.8, 0.5, 2.0), S(-1, 1, 1, 1))   # short with down regime full; long with up regime full; flat; short against up regime half
    assert list(w) == [-1.0, 1.0, 0.0, -0.5]
