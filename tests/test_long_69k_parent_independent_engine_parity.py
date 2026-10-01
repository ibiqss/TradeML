from __future__ import annotations

from analysis.strategy_factory.long_69k_parent_independent_engine_parity import ROUND_TRIP_COST_BPS, Trade, _canonical_check


def test_canonical_fee_reconciliation_uses_the_shared_fixed_cost_model() -> None:
    trade = Trade("t", "BTC", 100.0, 102.0, 180.0)
    assert ROUND_TRIP_COST_BPS == 20.0
    assert _canonical_check([trade])["status"] == "PASS"
