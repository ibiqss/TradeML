from __future__ import annotations

import pandas as pd

from analysis.strategy_factory.profit_portfolio_ablation_lab import _source_for_choices


def test_source_choice_uses_policy_and_preserves_independent_sleeves():
    rows = [
        {
            "candidate_id": "LONG_FROZEN_CORE_69K",
            "policy": "control",
            "guard_hypothesis": "core_guard",
            "symbol": "BTC",
            "side": "LONG",
            "entry_time": "2026-01-01T00:00:00Z",
            "exit_time": "2026-01-02T00:00:00Z",
            "initial_stop_distance_bps": 1000,
            "net_return_bps": 10,
        },
        {
            "candidate_id": "LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER",
            "policy": "control",
            "guard_hypothesis": "side_guard",
            "symbol": "BTC",
            "side": "LONG",
            "entry_time": "2026-01-01T00:00:00Z",
            "exit_time": "2026-01-02T00:00:00Z",
            "initial_stop_distance_bps": 650,
            "net_return_bps": 20,
        },
        {
            "candidate_id": "LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER",
            "policy": "extend18_ret600_stale3",
            "guard_hypothesis": "side_guard",
            "symbol": "BTC",
            "side": "LONG",
            "entry_time": "2026-01-01T00:00:00Z",
            "exit_time": "2026-01-02T18:00:00Z",
            "initial_stop_distance_bps": 650,
            "net_return_bps": 30,
        },
    ]
    source = _source_for_choices(
        pd.DataFrame(rows),
        {
            "LONG_FROZEN_CORE_69K": "control",
            "LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER": "extend18_ret600_stale3",
        },
    )
    assert len(source) == 2
    by_candidate = source.set_index("candidate_id")
    assert by_candidate.loc["LONG_SIDEWAYS_BARRIER_PATH_CLASSIFIER", "net_return_bps"] == 30
    assert by_candidate.loc["LONG_FROZEN_CORE_69K", "net_return_bps"] == 10
