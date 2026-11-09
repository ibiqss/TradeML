"""Hand-computed checks of tools/crowd_behavior.py and a leak check of its fitted label (2026-11-09)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import crowd_behavior as cb  # noqa: E402

IDX = pd.date_range("2024-01-01", periods=12, freq="D", tz="UTC")


def S(*x):
    return pd.Series(x, index=IDX[: len(x)], dtype=float)


def test_episodes_split_on_sign_and_on_gaps():
    z = S(0.5, 0.8, 1.0, -0.9, -1.0, 0.2, np.nan, 0.8, 0.5, 0.9)
    assert list(cb.episodes(z)) == [-1, 0, 0, 1, 1, -1, -1, 2, -1, 3]


def test_wait_mask_starts_on_the_first_fall_and_lasts_to_the_end():
    z = S(0.8, 1.0, 0.9, 1.2, 0.5, -0.8, -0.9)               # episode 0: first fall on day 2, then held through day 3; episode 1 only rises
    assert list(cb.wait_mask(z)) == [False, False, True, True, False, False, False]
    assert list(cb.wait_mask(S(0.9))) == [False]             # a one-day episode is never entered


def test_entry_label_is_fixed_for_the_whole_episode():
    z = S(0.5, 0.8, 1.0, 0.9, 0.5, -0.8)
    lab = pd.Series(["x", "a", "b", "c", "d", "e"], index=IDX[:6])
    assert list(cb.at_entry(lab, cb.episodes(z))) == ["none", "a", "a", "a", "none", "e"]


def test_price_label_compares_the_return_with_the_crowd():
    assert list(cb.price_label(S(0.02, -0.02, -0.02, 0.02, np.nan), S(1.0, 1.0, -1.0, -1.0, 1.0))) == ["with", "against", "with", "against", "missing"]


def test_own_label_uses_the_part_of_dz_price_cannot_explain_and_only_the_past():
    n = 400
    idx = pd.date_range("2023-01-01", periods=n, freq="D", tz="UTC")
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(n, 5)), index=idx)
    dz = -2.0 * X[0]                                         # dz is pure price reaction: residual ~ 0 ...
    noise = pd.Series(rng.normal(0, 1e-9, n), index=idx)
    y = dz + noise
    y.iloc[300] += 5.0                                       # ... except on day 300: +5 beyond price
    z = pd.Series(1.0, index=idx)
    lab = cb.own_label(y, X, z)
    assert (lab.iloc[:cb.MIN_TRAIN] == "missing").all() and lab.iloc[300] == "own"
    assert lab.iloc[300 - 1] in ("own", "price")
    y2 = y.copy()
    y2.iloc[350:] += rng.normal(0, 9, n - 350)               # later data cannot change earlier labels
    assert (cb.own_label(y2, X, z).iloc[:350] == lab.iloc[:350]).all()
    z2 = z * -1.0
    assert cb.own_label(y, X, z2).iloc[300] == "price"       # the same rise is against a short crowd
