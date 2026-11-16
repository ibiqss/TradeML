"""f1_lock_add (plan analysis/reports/f1_lock_add_20261116/PLAN_f1_lock_add.md): activated trailing lock, add trigger, delta book, causality."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import exit_sim as xs  # noqa: E402
import f1_lock_add as fl  # noqa: E402


def bars(closes):
    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]]
    return o, np.maximum(o, c), np.minimum(o, c), c


def test_lock_is_armed_only_after_profit_and_never_below_entry():
    o, h, l, c = bars([99, 97, 95, 96])  # long loses 5 %: an unarmed lock is not a loss stop
    assert xs.exit_path(o, h, l, c, 100.0, 1, trail=0.02, activate=0.03, floor=True)[2] == "TIME"
    o, h, l, c = bars([102, 104, 103.5, 101, 99])  # armed at +4 % close, trail 2 % -> level 101.92; bar 3 trades through it
    k, px, why = xs.exit_path(o, h, l, c, 100.0, 1, trail=0.02, activate=0.03, floor=True)
    assert why == "LOCK" and k == 3 and px == pytest.approx(104 * 0.98)
    o, h, l, c = bars([103.2, 101, 99])  # armed at +3.2 %, trail 5 % would sit at 98.04: the floor keeps it at the entry 100
    k, px, why = xs.exit_path(o, h, l, c, 100.0, 1, trail=0.05, activate=0.03, floor=True)
    assert why == "LOCK" and px == pytest.approx(100.0)
    o, h, l, c = bars([97, 95, 98])  # short side mirrors
    k, px, why = xs.exit_path(o, h, l, c, 100.0, -1, trail=0.02, activate=0.03, floor=True)
    assert why == "LOCK" and px == pytest.approx(95 * 1.02)


def test_plain_trailing_unchanged_without_activation():
    o, h, l, c = bars([101, 99, 98])
    assert xs.exit_path(o, h, l, c, 100.0, 1, trail=0.01)[2] == "STOP"


def test_episodes():
    assert fl.episodes([0, 1, 0.5, -1, -1, 0, 1]) == [(1, 2, 1), (3, 4, -1), (6, 6, 1)]


def test_add_and_lock_rules_are_causal_shift_test():
    rng = np.random.default_rng(3)
    c = 100 * np.cumprod(1 + rng.normal(0, 0.01, 200))
    o, h, l, _ = bars(c)
    size = np.r_[0.0, np.full(199, 1 / 3)]
    spans = [(1, 199, 1, 0.01, 0)]
    for rule in fl.VARIANTS.values():
        v1, e1, _ = fl.apply_rule(rule, o, h, l, c, size, spans)
        cut = 120
        c2 = c.copy()
        c2[cut:] *= 0.7  # the future changes
        o2, h2, l2, _ = bars(c2)
        v2, e2, _ = fl.apply_rule(rule, o2, h2, l2, c2, size, spans)
        assert np.allclose(v1[:cut], v2[:cut])  # sizes held up to bar cut-1 are decided before cut
        assert {k: p for k, p in e1.items() if k < cut} == {k: p for k, p in e2.items() if k < cut}


def test_add_triggers_on_close_and_acts_from_next_bar():
    c = np.array([100, 100.5, 101.2, 101.0, 102.0])
    o, h, l, _ = bars(c)
    size = np.r_[0.0, np.full(4, 0.3)]
    v, ex, cnt = fl.apply_rule(("episode", None, None, 1.0), o, h, l, c, size, [(1, 4, 1, 0.01, 0)])
    assert cnt["adds"] == 1 and not ex
    assert np.allclose(v, [0.0, 0.3, 0.3, 0.45, 0.45])  # +1.2 % close at bar 2 -> added from bar 3


def test_delta_book_is_zero_when_variant_equals_base_and_charges_extra_trades():
    c = np.array([100, 101, 102, 101, 103.0])
    fund = np.zeros(5)
    base = np.array([0.0, 0.3, 0.3, 0.3, 0.3])
    day = pd.Series(pd.to_datetime(["2024-01-01"] * 5, utc=True))
    assert fl.delta_book(c, fund, base, base.copy(), {}, day).abs().sum() == pytest.approx(0.0)
    var = np.array([0.0, 0.3, 0.3, 0.0, 0.0])
    d = fl.delta_book(c, fund, base, var, {2: 101.5}, day).iloc[0]
    fb = 0.0005
    price = 0.3 * (101.5 / 101 - 1) - 0.3 * (102 / 101 - 1) - 0.3 * (101 / 102 - 1) - 0.3 * (103 / 101 - 1)
    assert d == pytest.approx(price - 0.3 * (fb + xs.STOP_SLIP))
