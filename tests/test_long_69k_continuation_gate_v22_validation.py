from analysis.strategy_factory.long_69k_continuation_gate_v22_validation import (
    _weighted_actual,
    _weighted_stress,
)
from analysis.strategy_factory.long_69k_parent_regime_context_oos_screen import stats


def test_regime_stats_preserves_canonical_net_key():
    rows = [{"net_return_bps": 125.0}, {"net_return_bps": -25.0}]
    result = stats(rows)
    assert result["trade_count"] == 2
    assert result["net_return_bps"] == 100.0
    assert result["profit_factor"] == 5.0


def test_weighted_add_metrics_keep_leg_fractions_and_costs_separate():
    rows = [{
        "add1_triggered": True,
        "add1_net_return_bps": 100.0,
        "add2_triggered": True,
        "add2_net_return_bps": 200.0,
    }]
    actual, count = _weighted_actual(rows)
    assert count == 2
    assert actual == 125.0
    assert _weighted_stress(rows, extra_bps=20.0) == 105.0
