"""f1_partial_tp (plan analysis/reports/f1_partial_tp_20261117/PLAN_f1_partial_tp.md): fills, gaps, day reset, causality."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_partial_tp as tp  # noqa: E402


def bars(closes):
    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]]
    return o, np.maximum(o, c), np.minimum(o, c), c


def test_ladder_fills_at_levels_and_gap_open():
    o, h, l, c = bars([100, 101.5, 102.5, 101, 106])  # long, sigma 1 %: +1 % at bar 2, +2 % via gap at bar 4 (open 101 -> high 106, fill 102)
    size = np.r_[0.0, np.ones(4)]
    pre, post, fills, n = tp.apply_tp(tp.VARIANTS["TP_EP_3"], o, h, l, c, size, [(1, 4, 1, 0.01, 0)])
    assert n == 2 and fills[1][0][1] == pytest.approx(101.0) and fills[2][0][1] == pytest.approx(102.0)
    assert post[1] == pytest.approx(2 / 3) and post[4] == pytest.approx(1 / 3) and pre[2] == pytest.approx(2 / 3)
    o, h, l, c = bars([100, 99, 96])  # short: gap below the level fills at the better open
    o[2] = 97.5
    pre, post, fills, n = tp.apply_tp(tp.VARIANTS["TP_EP_H2"], o, np.maximum(o, c), np.minimum(o, c), c, -np.r_[0.0, np.ones(2)], [(1, 2, -1, 0.01, 0)])
    assert fills[2][0][1] == pytest.approx(97.5) and post[2] == pytest.approx(-0.5)


def test_day_scope_restores_full_size_next_day():
    o, h, l, c = bars([100, 102, 102, 102])
    size = np.r_[0.0, np.ones(3)]
    spans = [(1, 1, 1, 0.01, 0), (2, 3, 1, 0.01, 1)]  # day 2 reference is the close of bar 1 (102): no fill on flat bars
    pre, post, fills, _ = tp.apply_tp(tp.VARIANTS["TP_DAY_H1"], o, h, l, c, size, spans)
    assert post[1] == pytest.approx(0.5) and pre[2] == pytest.approx(1.0) and 2 not in fills


def test_delta_book_zero_without_fills_and_costs_maker():
    c = np.array([100.0, 101, 102])
    base = np.r_[0.0, 1, 1]
    bar_day = np.array([0, 0, 0])
    d0 = tp.delta_book(c, np.zeros(3), base, base.copy(), base.copy(), {}, bar_day)
    assert d0.abs().sum() == pytest.approx(0.0)


def test_causal_shift():
    rng = np.random.default_rng(5)
    c = 100 * np.cumprod(1 + rng.normal(0, 0.01, 200))
    o, h, l, _ = bars(c)
    size = np.r_[0.0, np.full(199, 1 / 3)]
    spans = [(1, 199, 1, 0.01, 0)]
    for rule in tp.VARIANTS.values():
        a = tp.apply_tp(rule, o, h, l, c, size, spans)
        c2 = c.copy()
        c2[120:] *= 1.3
        o2, h2, l2, _ = bars(c2)
        b = tp.apply_tp(rule, o2, h2, l2, c2, size, spans)
        assert np.allclose(a[1][:120], b[1][:120])
        assert {k: v for k, v in a[2].items() if k < 120} == {k: v for k, v in b[2].items() if k < 120}
