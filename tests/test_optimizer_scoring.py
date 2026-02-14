# -*- coding: utf-8 -*-
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

from hybrid_optimizer import (
    _apply_factor,
    _consistency_factor,
    _quality_factor,
    _robustness_factor,
)


def test_apply_factor_penalizes_negative_scores_with_small_factor():
    score = -0.1
    penalized = _apply_factor(score, 0.5)
    assert penalized < score


def test_apply_factor_rewards_negative_scores_with_large_factor():
    score = -0.1
    rewarded = _apply_factor(score, 1.2)
    assert rewarded > score


def test_consistency_factor_has_floor():
    assert _consistency_factor(0.0) == 0.75
    assert _consistency_factor(1.0) == 1.0


def test_robustness_factor_worse_stress_returns_lower_multiplier():
    better = _robustness_factor(-5.0, 10.0, -6.0, 11.0)
    worse = _robustness_factor(-5.0, 10.0, -20.0, 25.0)
    assert worse < better


def test_quality_factor_prefers_better_trade_mix():
    low = _quality_factor(0.5, 0.1, 0.7)
    high = _quality_factor(1.3, 0.4, 0.2)
    assert high > low
