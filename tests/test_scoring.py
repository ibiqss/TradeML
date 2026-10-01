from __future__ import annotations

import pytest

from analysis.scoring import score_result


def _result(pnl: float) -> dict[str, float | int]:
    return {
        "sharpe_ratio": 0.0,
        "win_rate": 50.0,
        "total_pnl_pct": pnl,
        "max_drawdown": 10.0,
        "profit_factor": 1.0,
        "total_trades": 10,
    }


def test_negative_pnl_score_worsens_monotonically():
    scores = [score_result(_result(pnl)) for pnl in (0.0, -1.0, -30.0, -30.1, -100.0)]
    assert scores == sorted(scores, reverse=True)


def test_negative_pnl_score_is_continuous_around_old_cutoff():
    at_cutoff = score_result(_result(-30.0))
    just_below = score_result(_result(-30.1))
    assert just_below < at_cutoff
    assert just_below == pytest.approx(at_cutoff, abs=0.001)


def test_positive_result_scoring_semantics_are_unchanged():
    result = _result(10.0)
    assert score_result(result) == pytest.approx(0.16)
